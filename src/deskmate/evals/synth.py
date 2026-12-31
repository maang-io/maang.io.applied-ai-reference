"""Synthetic eval cases: ask a model to write customer questions from the help articles.

    uv run python -m deskmate.evals.synth generate --mode plain  --out plain.jsonl
    uv run python -m deskmate.evals.synth generate --mode varied --out varied.jsonl
    uv run python -m deskmate.evals.synth dedupe plain.jsonl varied.jsonl --out candidates.jsonl

`generate` makes candidates. They are not cases yet: a person reads every one, checks the
expected answer against the article, and keeps or rejects it. `dedupe` removes questions
that are nearly the same as an earlier one, which is most of what a plain prompt produces.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from ..assistant import HELPDOCS
from ..llm import Provider, get_provider, user
from ..meter import MeteredProvider


class Candidate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str
    expected: str  # what a correct answer says, taken from the article
    key_phrases: list[str]  # short phrases a correct answer must contain


class Batch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    cases: list[Candidate]


SYSTEM = """You write test questions for a customer support assistant at Kestrel Bikes, \
an online bike shop.

You are given one help centre article. Write customer messages that this article answers.
- Every question must be answerable from the article alone. Do not use outside knowledge.
- `expected` says what a correct answer states, with the exact figures from the article.
- `key_phrases` lists one to three short phrases (a number, a word) that any correct \
answer would contain."""

PLAIN = "Write {n} questions a customer might ask about this article."

VARIED = """Write {n} customer messages, one for each line below. Each line says who is \
writing and what shape the message has. Make the messages sound like different people.

{slots}"""

# Who is writing, and what shape the message has. `slots` walks these two lists at
# different speeds, so each call gets a different mix and nothing is left to chance.
WRITERS = [
    "a first-time buyer who knows nothing about bikes",
    "an annoyed customer typing fast: lower case, no punctuation, a typo or two",
    "an experienced cyclist who uses the technical words",
    "a parent buying for a teenager",
    "someone whose first language is not English: short, simple sentences",
    "a customer who already tried something and it did not work",
    "a small business owner buying three bikes",
]
SHAPES = [
    "one direct question about a single fact",
    "a situation with a date, a price or a count, where the answer depends on a condition",
    "a message that states something the article contradicts, then asks a question",
    "two questions in one message",
    "a question about an exception or a limit in the article",
]


def slots(n: int, offset: int) -> list[str]:
    """`n` (writer, shape) pairs. A different offset gives a different mix."""
    return [
        f"{i + 1}. {WRITERS[(offset + i) % len(WRITERS)]}; {SHAPES[(offset * 2 + i) % len(SHAPES)]}"
        for i in range(n)
    ]


def generate(
    llm: Provider, article: str, text: str, *, mode: str, n: int, call: int = 0
) -> list[dict]:
    """One model call: `n` candidates for one article. `call` numbers the calls so far."""
    if mode == "plain":
        ask = PLAIN.format(n=n)
    elif mode == "varied":
        ask = VARIED.format(n=n, slots="\n".join(slots(n, call)))
    else:
        raise ValueError("mode must be 'plain' or 'varied'")
    prompt = f'<article name="{article}">\n{text}\n</article>\n\n{ask}'
    batch, _ = llm.structured([user(prompt)], Batch, system=SYSTEM, max_tokens=4000)
    return [
        {"article": article, "mode": mode, "call": call, **candidate.model_dump()}
        for candidate in batch.cases
    ]


# -- near-duplicates -----------------------------------------------------------

_STOP = frozenset(
    "a an the is are was were do does did can could will would should i my me you your we our "
    "it its to of in on for with and or if how what when which that this there be have has "
    "am not no any get got just about from at as by so than then them they their one".split()
)


def content_words(text: str) -> frozenset[str]:
    """The words that carry the question: lower case, no punctuation, no filler words.

    A trailing "s" is dropped, so "days" and "day" count as the same word.
    """
    words = re.findall(r"[a-z0-9$%.]+", text.lower().replace("\u2019", "'"))
    cleaned = (w.strip(".").removesuffix("s") for w in words)
    return frozenset(w for w in cleaned if w and w not in _STOP)


def similarity(a: str, b: str) -> float:
    """Shared content words divided by all content words (Jaccard). 1.0: the same words."""
    wa, wb = content_words(a), content_words(b)
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / len(wa | wb)


def dedupe(
    questions: list[str], *, threshold: float = 0.5, against: list[str] | None = None
) -> tuple[list[int], list[tuple[int, str, float]]]:
    """Keep each question unless it is too similar to one already kept (or one in `against`).

    Returns the indexes kept, and for each one dropped: its index, the question it matched
    and the score. Word overlap only catches questions that share words. Two questions
    that ask the same thing in different words get through, so a person still reads the
    survivors.
    """
    kept: list[int] = []
    dropped: list[tuple[int, str, float]] = []
    earlier = list(against or [])
    for index, question in enumerate(questions):
        best = max(earlier, key=lambda other: similarity(question, other), default=None)
        score = similarity(question, best) if best is not None else 0.0
        if best is not None and score >= threshold:
            dropped.append((index, best, score))
        else:
            kept.append(index)
            earlier.append(question)
    return kept, dropped


# -- command line --------------------------------------------------------------


def _read(path: str) -> list[dict]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def _write(path: str, rows: list[dict]) -> None:
    with Path(path).open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate and de-duplicate synthetic cases.")
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("generate", help="ask the model for candidate questions")
    gen.add_argument("--mode", choices=["plain", "varied"], default="varied")
    gen.add_argument("--rounds", type=int, default=2, help="calls per article")
    gen.add_argument("--per-call", type=int, default=5, help="questions per call")
    gen.add_argument("--out", required=True)
    gen.add_argument("--ledger", metavar="PATH", help="append each model call as a JSON line")
    dd = sub.add_parser("dedupe", help="drop questions that nearly repeat an earlier one")
    dd.add_argument("files", nargs="+")
    dd.add_argument("--against", action="append", default=[], metavar="DATASET")
    dd.add_argument("--threshold", type=float, default=0.5)
    dd.add_argument("--out")
    dd.add_argument("--show", type=int, default=8, help="how many dropped pairs to print")
    args = parser.parse_args()

    if args.command == "generate":
        inner = get_provider()
        if inner.name == "fake":
            sys.exit(
                "generate needs a real provider: the fake provider cannot write questions.\n"
                "The candidates from one real run are in data/evals/synthetic/; "
                "`dedupe` runs on them with no key."
            )
        llm = MeteredProvider(inner, ledger_path=args.ledger)
        rows: list[dict] = []
        call = 0
        for path in sorted(HELPDOCS.glob("*.md")):
            for _ in range(args.rounds):
                rows += generate(
                    llm,
                    path.stem,
                    path.read_text(encoding="utf-8").strip(),
                    mode=args.mode,
                    n=args.per_call,
                    call=call,
                )
                call += 1
        _write(args.out, rows)
        t = llm.totals()
        print(f"{len(rows)} candidates from {t.calls} calls, mode {args.mode}")
        print(f"tokens  {t.input_tokens} in, {t.output_tokens} out")
        print(f"cost    ${t.cost_usd:.6f}")
        print(f"saved to {args.out}")
        return

    rows = [row for f in args.files for row in _read(f)]
    against = [row["question"] for f in args.against for row in _read(f)]
    kept, dropped = dedupe(
        [row["question"] for row in rows], threshold=args.threshold, against=against
    )
    print(f"candidates  {len(rows)}")
    for mode in sorted({row.get("mode", "?") for row in rows}):
        total = sum(row.get("mode", "?") == mode for row in rows)
        left = sum(rows[i].get("mode", "?") == mode for i in kept)
        print(f"  {mode:<8}  {total} in, {total - left} dropped, {left} kept")
    print(f"dropped     {len(dropped)}  (word overlap of {args.threshold} or more)")
    print(f"kept        {len(kept)}")
    for index, match, score in dropped[: args.show]:
        print(f"\n  {score:.2f}  dropped: {rows[index]['question']}\n        matched: {match}")
    if args.out:
        _write(args.out, [rows[i] for i in kept])
        print(f"\nsaved {len(kept)} to {args.out}")


if __name__ == "__main__":
    main()
