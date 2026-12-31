"""Count tokens before you send anything.

uv run python -m deskmate.tokens "some text" "more text"   # one row per text
uv run python -m deskmate.tokens --file data/helpdocs/returns.md
uv run python -m deskmate.tokens --system                  # the DeskMate v0 system prompt

Each text is counted as one request that holds only that text as a user message, so
the count includes the few tokens the API adds around every message.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .llm import TokenCounter, get_provider, user
from .models import model_info, resolve_model


def measure(llm: TokenCounter, text: str) -> tuple[int, int, int]:
    """Characters, words (split on spaces) and tokens of one text."""
    return len(text), len(text.split()), llm.count_tokens([user(text)])


def main() -> None:
    parser = argparse.ArgumentParser(description="Count the tokens in some text.")
    parser.add_argument("texts", nargs="*")
    parser.add_argument("--file", action="append", default=[], metavar="PATH")
    parser.add_argument(
        "--system", action="store_true", help="count the DeskMate v0 system prompt instead"
    )
    args = parser.parse_args()

    llm = get_provider()
    if not isinstance(llm, TokenCounter):
        sys.exit(f"the {llm.name} provider cannot count tokens")
    model = resolve_model(llm.name)

    if args.system:
        from .assistant import system_prompt

        question = "How do I start a return?"
        prompt = system_prompt()
        total = llm.count_tokens([user(question)], system=prompt)
        alone = llm.count_tokens([user(question)])
        window = model_info(llm.name, model).get("context_tokens")
        print(f"model                       {model}")
        print(f"system prompt               {len(prompt)} characters, {len(prompt.split())} words")
        print(f"question                    {question!r}")
        print(f"question alone              {alone} tokens")
        print(f"system prompt + question    {total} tokens")
        print(f"so the system prompt adds   {total - alone} tokens")
        if window:
            print(f"context size (models.yml)   {window} tokens")
            print(f"share of the context used   {total / window:.2%}")
        else:
            print("context size (models.yml)   not set for this model")
        return

    items = [(text, text) for text in args.texts]
    items += [(path, Path(path).read_text(encoding="utf-8")) for path in args.file]
    if not items:
        parser.error("give some text, --file PATH or --system")

    print(f"model  {model}" + ("  (rough estimate, not a real tokenizer)" * (llm.name == "fake")))
    print(f"{'chars':>6} {'words':>6} {'tokens':>7}  text")
    for label, text in items:
        chars, words, tokens = measure(llm, text)
        shown = label if len(label) <= 60 else label[:57] + "..."
        print(f"{chars:>6} {words:>6} {tokens:>7}  {shown}")


if __name__ == "__main__":
    main()
