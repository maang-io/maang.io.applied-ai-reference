"""Remove personal data from a customer message before it becomes an eval case.

    uv run python -m deskmate.evals.scrub data/evals/raw-messages.jsonl

Patterns catch what has a shape: email addresses, phone numbers, order numbers, card
numbers. They do not catch what has no shape: a name, a street, an employer. So this is
the first pass, and a person still reads every message before it goes in a dataset.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

# Order matters: a card number would also match the phone pattern, so it goes first.
PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    ("email", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"), "[email]"),
    ("card", re.compile(r"\b(?:\d[ -]?){15}\d\b"), "[card number]"),
    ("order", re.compile(r"\bKB-\d{6}\b"), "KB-000000"),
    # Not a date such as 2026-03-14: the first version of this pattern replaced those too.
    ("phone", re.compile(r"(?<![\w-])(?!\d{4}-\d{2}-\d{2}\b)\+?\d[\d ().-]{7,}\d\b"), "[phone]"),
]


def scrub(text: str) -> tuple[str, dict[str, int]]:
    """The text with each pattern replaced, and how many of each kind were replaced."""
    counts: dict[str, int] = {}
    for name, pattern, replacement in PATTERNS:
        text, n = pattern.subn(replacement, text)
        if n:
            counts[name] = n
    return text, counts


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit('usage: python -m deskmate.evals.scrub FILE.jsonl  (one {"text": ...} per line)')
    totals: dict[str, int] = {}
    for line in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        clean, counts = scrub(row["text"])
        for name, n in counts.items():
            totals[name] = totals.get(name, 0) + n
        print(f"{row.get('id', '-')}\n  before: {row['text']}\n  after:  {clean}\n")
    print("replaced: " + (", ".join(f"{n} {name}" for name, n in totals.items()) or "nothing"))


if __name__ == "__main__":
    main()
