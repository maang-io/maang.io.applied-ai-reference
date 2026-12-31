"""uv run python -m deskmate.evals [--judge] [--dataset PATH] [--show CASE_ID]"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ..assistant import answer
from ..llm import get_provider
from . import contains_all, contains_none, judge, load_cases, max_words, run

DEFAULT = Path(__file__).resolve().parents[3] / "data" / "evals" / "support-v0.jsonl"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the DeskMate eval.")
    parser.add_argument("--dataset", default=str(DEFAULT))
    parser.add_argument("--judge", action="store_true", help="also grade with a model")
    parser.add_argument("--show", metavar="CASE_ID", help="print one case's answer and grades")
    parser.add_argument("--min-pass-rate", type=float, default=0.0)
    args = parser.parse_args()

    llm = get_provider()
    graders = [contains_all, contains_none, max_words(80)]
    if args.judge:
        graders.append(judge(llm))

    report = run(load_cases(args.dataset), lambda q: answer(llm, q), graders)

    if args.show:
        result = next((r for r in report.results if r.case.id == args.show), None)
        if result is None:
            sys.exit(f"no case with id {args.show!r}")
        print(f"Q: {result.case.question}\n\nA: {result.answer}\n")
        for g in result.grades:
            print(f"{'pass' if g.passed else 'FAIL'}  {g.grader}  {g.reason}")
    else:
        print(report.table())

    if report.pass_rate < args.min_pass_rate:
        sys.exit(f"pass rate {report.pass_rate:.0%} is below {args.min_pass_rate:.0%}")


if __name__ == "__main__":
    main()
