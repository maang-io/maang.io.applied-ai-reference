"""Run the DeskMate eval.

uv run python -m deskmate.evals [--judge] [--dataset PATH] [--show CASE_ID]
                                 [--save PATH] [--answers PATH] [--min-pass-rate N]
                                 [--split dev|heldout] [--prompt NAME/VERSION]
                                 [--judge-prompt NAME/VERSION] [--judge-extra NAME/VERSION]
                                 [--check NAME] [--ledger PATH]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ..assistant import answer, load_articles
from ..llm import get_provider, user
from ..llm.types import Completion
from . import contains_all, contains_none, judge, load_cases, max_words, run
from .graders import EXTRA_CHECKS, judge_prompt

DEFAULT = Path(__file__).resolve().parents[3] / "data" / "evals" / "support-v0.jsonl"


def save(report, path: str) -> None:
    """One line per case: the question, the answer and each grade. Grade these yourself later."""
    with Path(path).open("w", encoding="utf-8") as f:
        for r in report.results:
            row = {
                "id": r.case.id,
                "kind": r.case.kind,
                "question": r.case.question,
                "answer": r.answer,
                "passed": r.passed,
                "grades": [
                    {"grader": g.grader, "passed": g.passed, "reason": g.reason} for g in r.grades
                ],
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def saved_answers(path: str):
    """A stand-in system that returns the answers saved by an earlier run, by question."""
    by_question = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            by_question[row["question"]] = row["answer"]

    def system(question: str) -> Completion:
        if question not in by_question:
            sys.exit(f"{path} has no saved answer for: {question}")
        return Completion(text=by_question[question], model="saved", provider="saved")

    return system


def prompt_system(llm, label: str):
    """DeskMate with its system prompt read from `prompts/<name>/<version>.md`.

    The eval can then compare two versions of the prompt without a change to the code.
    `prompts/deskmate/v0.md` is the prompt in `deskmate.assistant`, word for word.
    """
    from ..prompts import load_prompt

    name, _, version = label.partition("/")
    system = load_prompt(name, version or None).render(articles=load_articles())
    return lambda question: llm.complete([user(question)], system=system, max_tokens=2000)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the DeskMate eval.")
    parser.add_argument("--dataset", default=str(DEFAULT))
    parser.add_argument("--judge", action="store_true", help="also grade with a model")
    parser.add_argument("--show", metavar="CASE_ID", help="print one case's answer and grades")
    parser.add_argument("--save", metavar="PATH", help="write every answer and grade as JSON lines")
    parser.add_argument(
        "--answers",
        metavar="PATH",
        help="grade the answers in a file written by --save, without calling the assistant again",
    )
    parser.add_argument("--min-pass-rate", type=float, default=0.0)
    parser.add_argument("--split", choices=["dev", "heldout"], help="only the cases of one split")
    parser.add_argument(
        "--prompt",
        metavar="NAME/VERSION",
        help="read DeskMate's system prompt from a prompt file, for example deskmate/v1",
    )
    parser.add_argument(
        "--judge-prompt",
        metavar="NAME/VERSION",
        help="with --judge: the judge's prompt file, for example judge/v3 (default: judge/v1)",
    )
    parser.add_argument(
        "--judge-extra",
        action="append",
        default=[],
        metavar="NAME/VERSION",
        help="add a second model grader with its own prompt file, for example judge/focus",
    )
    parser.add_argument(
        "--check",
        action="append",
        default=[],
        choices=sorted(EXTRA_CHECKS),
        help="add a code grader that is not on by default (may be repeated)",
    )
    parser.add_argument("--ledger", metavar="PATH", help="append every model call as a JSON line")
    args = parser.parse_args()

    llm = get_provider()
    if args.ledger:
        from ..meter import MeteredProvider

        llm = MeteredProvider(llm, ledger_path=args.ledger)
    graders = [contains_all, contains_none, max_words(80)]
    graders += [EXTRA_CHECKS[name] for name in args.check]
    if (args.judge or args.judge_extra) and llm.name == "fake":
        sys.exit("--judge needs a real provider: the fake provider cannot grade an answer")
    if args.judge:
        if args.judge_prompt:
            graders.append(judge(llm, system=judge_prompt(args.judge_prompt), max_tokens=8000))
        else:
            graders.append(judge(llm))
    for label in args.judge_extra:
        # The grade is named after the version: judge/focus adds a grader called "focus".
        graders.append(judge(llm, system=judge_prompt(label), name=label.rpartition("/")[2]))

    if args.answers:
        system = saved_answers(args.answers)
    elif args.prompt:
        system = prompt_system(llm, args.prompt)
    else:
        system = lambda q: answer(llm, q)  # noqa: E731
    report = run(load_cases(args.dataset, args.split), system, graders)

    if args.save:
        save(report, args.save)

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
