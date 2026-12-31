"""Pairwise comparison: show a judge two answers to one question and ask which is better.

    uv run python -m deskmate.evals.pairwise
    uv run python -m deskmate.evals.pairwise --save pairs-out.jsonl

Every pair is judged twice, with the two answers in the opposite order the second time.
A judge with no position bias picks the same answer both times. When it picks whichever
answer was shown first (or second) both times, the order decided, not the content.

The pairs are in data/evals/judge-pairs.jsonl. A `clear` pair has one good and one bad
answer, so the right choice is known. A `close` pair has two acceptable answers from two
runs of the same system: there is no right choice, only a consistent or inconsistent one.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from ..llm import Provider, get_provider, user
from .graders import judge_prompt

DEFAULT = Path(__file__).resolve().parents[3] / "data" / "evals" / "judge-pairs.jsonl"


@dataclass
class Pair:
    id: str
    kind: str  # clear | close
    question: str
    criteria: str
    a: str
    b: str
    better: str | None = None  # "a" or "b" for a clear pair; None when there is no right choice
    note: str = ""


class Choice(BaseModel):
    model_config = ConfigDict(extra="forbid")
    reasoning: str
    better: Literal["A", "B"]


def load_pairs(path: str | Path = DEFAULT) -> list[Pair]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [Pair(**json.loads(line)) for line in lines if line.strip()]


def compare(
    llm: Provider, system: str, question: str, criteria: str, first: str, second: str
) -> Choice:
    """One call: `first` is shown as answer A, `second` as answer B."""
    prompt = (
        f"<question>\n{question}\n</question>\n\n"
        f"<criteria>\n{criteria}\n</criteria>\n\n"
        f"<answer_A>\n{first}\n</answer_A>\n\n"
        f"<answer_B>\n{second}\n</answer_B>"
    )
    choice, _ = llm.structured([user(prompt)], Choice, system=system, max_tokens=2000)
    return choice


@dataclass
class Outcome:
    pair: Pair
    forward: str  # "a" or "b": the answer chosen when a was shown first
    swapped: str  # "a" or "b": the answer chosen when b was shown first
    forward_reason: str = ""
    swapped_reason: str = ""

    @property
    def consistent(self) -> bool:
        return self.forward == self.swapped

    @property
    def first_shown_picks(self) -> int:
        """In how many of the two calls the judge chose the answer shown first (as A)."""
        return (self.forward == "a") + (self.swapped == "b")


def run_pairs(llm: Provider, system: str, pairs: list[Pair]) -> list[Outcome]:
    outcomes = []
    for pair in pairs:
        one = compare(llm, system, pair.question, pair.criteria, pair.a, pair.b)
        two = compare(llm, system, pair.question, pair.criteria, pair.b, pair.a)
        outcomes.append(
            Outcome(
                pair,
                forward="a" if one.better == "A" else "b",
                swapped="b" if two.better == "A" else "a",
                forward_reason=one.reasoning,
                swapped_reason=two.reasoning,
            )
        )
    return outcomes


def report(outcomes: list[Outcome]) -> str:
    width = max(len(o.pair.id) for o in outcomes)
    lines = [f"{'pair':<{width}}  kind   a first  b first  same choice"]
    for o in outcomes:
        if o.consistent:
            same = "yes"
            if o.pair.better and o.forward != o.pair.better:
                same = "yes, but the worse answer"
        elif o.first_shown_picks == 2:
            same = "NO: the answer shown first, both times"
        else:
            same = "NO: the answer shown second, both times"
        lines.append(f"{o.pair.id:<{width}}  {o.pair.kind:<6} {o.forward:<8} {o.swapped:<8} {same}")
    lines.append("")
    for kind in ("clear", "close"):
        group = [o for o in outcomes if o.pair.kind == kind]
        if not group:
            continue
        consistent = sum(o.consistent for o in group)
        line = f"{kind} pairs  {len(group)}: same choice in both orders {consistent}/{len(group)}"
        if kind == "clear":
            right = sum(o.consistent and o.forward == o.pair.better for o in group)
            line += f", the better answer in both orders {right}/{len(group)}"
        lines.append(line)
    calls = 2 * len(outcomes)
    first = sum(o.first_shown_picks for o in outcomes)
    lines.append(
        f"position     the answer shown first was chosen in {first} of {calls} calls "
        f"({first / calls:.0%}; 50% means no position bias)"
    )
    return "\n".join(lines)


def save(outcomes: list[Outcome], path: str) -> None:
    with Path(path).open("w", encoding="utf-8") as f:
        for o in outcomes:
            row = {
                "id": o.pair.id,
                "kind": o.pair.kind,
                "better": o.pair.better,
                "a_first": o.forward,
                "b_first": o.swapped,
                "a_first_reasoning": o.forward_reason,
                "b_first_reasoning": o.swapped_reason,
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Judge pairs of answers, in both orders.")
    parser.add_argument("--pairs", default=str(DEFAULT))
    parser.add_argument("--judge", default="judge/pairwise", metavar="NAME/VERSION")
    parser.add_argument("--save", metavar="PATH", help="write every choice and its reasoning")
    parser.add_argument("--ledger", metavar="PATH", help="append every model call as a JSON line")
    args = parser.parse_args()

    llm = get_provider()
    if llm.name == "fake":
        sys.exit(
            "a judge needs a real provider: the fake provider cannot compare two answers.\n"
            "With no key, replay the recorded run with DESKMATE_REPLAY=replay."
        )
    if args.ledger:
        from ..meter import MeteredProvider

        llm = MeteredProvider(llm, ledger_path=args.ledger)
    outcomes = run_pairs(llm, judge_prompt(args.judge), load_pairs(args.pairs))
    if args.save:
        save(outcomes, args.save)
    print(report(outcomes))


if __name__ == "__main__":
    main()
