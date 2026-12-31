"""Calibrate a judge: measure a judge prompt against answers that already have a label.

    uv run python -m deskmate.evals.calibrate --judge judge/v1
    uv run python -m deskmate.evals.calibrate --judge judge/mine --runs 3 --save mine.jsonl
    uv run python -m deskmate.evals.calibrate --baseline pass        # no model: pass everything

The labelled answers are in data/evals/judge-calibration.jsonl. Each has a reference label,
pass or fail. The judge grades every answer and this prints how often it agrees, the
2 x 2 table, and each disagreement with the judge's reasoning.

A judge prompt is a file, `prompts/<name>/<version>.md`. Write your own as
`prompts/judge/mine.md` and name it with `--judge judge/mine`.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from ..llm import get_provider
from .dataset import Case
from .graders import Grade, judge, judge_prompt

DEFAULT = Path(__file__).resolve().parents[3] / "data" / "evals" / "judge-calibration.jsonl"


NO_VERDICT = "no verdict"
JUDGE_MAX_TOKENS = 8000  # room for a judge that reads the articles and thinks before it answers


@dataclass
class Labelled:
    """One answer with its reference label."""

    id: str
    question: str
    criteria: str
    answer: str
    label: str  # pass | fail
    reason: str = ""  # one line: why the label is what it is
    source: str = ""  # which system wrote the answer
    case_id: str = ""  # the eval case the question comes from

    @property
    def good(self) -> bool:
        return self.label == "pass"


def load_labelled(path: str | Path = DEFAULT) -> list[Labelled]:
    rows = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = Labelled(**json.loads(line))
        except (json.JSONDecodeError, TypeError) as err:
            raise ValueError(f"{path}:{number}: bad row: {err}") from err
        if row.label not in ("pass", "fail"):
            raise ValueError(f"{path}:{number}: label must be pass or fail, not {row.label!r}")
        rows.append(row)
    return rows


@dataclass
class Table:
    """The 2 x 2 table: reference label against judge verdict."""

    both_pass: int = 0  # good answer, judge passed it
    good_failed: int = 0  # good answer, judge failed it
    bad_passed: int = 0  # bad answer, judge passed it
    both_fail: int = 0  # bad answer, judge failed it

    @property
    def total(self) -> int:
        return self.both_pass + self.good_failed + self.bad_passed + self.both_fail

    @property
    def agree(self) -> int:
        return self.both_pass + self.both_fail

    @property
    def agreement(self) -> float:
        return self.agree / self.total if self.total else 0.0

    @property
    def good(self) -> int:
        return self.both_pass + self.good_failed

    @property
    def bad(self) -> int:
        return self.bad_passed + self.both_fail

    @property
    def kappa(self) -> float:
        """Cohen's kappa: agreement beyond what two graders would reach by chance.

        0 means no better than chance, 1 means they always agree. A judge that passes
        everything scores 0 here, however high its plain agreement is.
        """
        n = self.total
        if n == 0:
            return 0.0
        judge_pass = self.both_pass + self.bad_passed
        chance = (self.good * judge_pass + self.bad * (n - judge_pass)) / (n * n)
        return 0.0 if chance == 1 else (self.agreement - chance) / (1 - chance)


def table(rows: list[Labelled], verdicts: list[bool]) -> Table:
    t = Table()
    for row, passed in zip(rows, verdicts, strict=True):
        if row.good and passed:
            t.both_pass += 1
        elif row.good:
            t.good_failed += 1
        elif passed:
            t.bad_passed += 1
        else:
            t.both_fail += 1
    return t


@dataclass
class Calibration:
    name: str
    rows: list[Labelled]
    runs: list[list[Grade]] = field(default_factory=list)  # one list of grades per run

    def table(self, run: int = 0) -> Table:
        return table(self.rows, [g.passed for g in self.runs[run]])

    def disagreements(self, run: int = 0) -> list[tuple[Labelled, Grade]]:
        pairs = zip(self.rows, self.runs[run], strict=True)
        return [(row, g) for row, g in pairs if row.good != g.passed]

    def unstable(self) -> list[tuple[Labelled, list[bool]]]:
        """The answers whose verdict was not the same in every run."""
        out = []
        for i, row in enumerate(self.rows):
            verdicts = [run[i].passed for run in self.runs]
            if len(set(verdicts)) > 1:
                out.append((row, verdicts))
        return out

    def report(self) -> str:
        t = self.table()
        lines = [
            f"judge    {self.name}",
            f"answers  {t.total}  ({t.good} pass and {t.bad} fail by the reference labels)",
            "",
            f"{'':<18}{'judge: pass':>12}{'judge: fail':>13}",
            f"{'reference: pass':<18}{t.both_pass:>12}{t.good_failed:>13}",
            f"{'reference: fail':<18}{t.bad_passed:>12}{t.both_fail:>13}",
            "",
            f"agreement            {t.agree}/{t.total} = {t.agreement:.0%}",
            f"bad answers passed   {t.bad_passed} of {t.bad}",
            f"good answers failed  {t.good_failed} of {t.good}",
            f"kappa                {t.kappa:.2f}",
        ]
        missing = sum(g.reason.startswith(NO_VERDICT) for g in self.runs[0])
        if missing:
            lines.append(f"no verdict           {missing}  (counted as fail)")
        if len(self.runs) > 1:
            lines += ["", f"{'run':<5}{'agreement':<12}{'bad passed':<12}good failed"]
            for i in range(len(self.runs)):
                r = self.table(i)
                lines.append(
                    f"{i + 1:<5}{f'{r.agree}/{r.total}':<12}{r.bad_passed:<12}{r.good_failed}"
                )
            unstable = self.unstable()
            same = len(self.rows) - len(unstable)
            lines.append(f"same verdict in all {len(self.runs)} runs: {same}/{len(self.rows)}")
            for row, verdicts in unstable:
                marks = ", ".join("pass" if v else "fail" for v in verdicts)
                lines.append(f"  {row.id}  reference {row.label}; judge: {marks}")
        wrong = self.disagreements()
        if wrong:
            heading = "disagreements" + (" (run 1)" if len(self.runs) > 1 else "")
            lines += ["", heading]
        for row, g in wrong:
            lines.append(
                f"  {row.id}  reference {row.label}, judge {'pass' if g.passed else 'fail'}"
                f"  [{row.source}]"
            )
            lines.append(f"      label: {row.reason}")
            lines.append(f"      judge: {g.reason}")
        return "\n".join(lines)


def calibrate(
    rows: list[Labelled],
    grader: Callable[[Case, str], Grade],
    *,
    name: str = "judge",
    runs: int = 1,
) -> Calibration:
    """Grade every labelled answer `runs` times with `grader` (anything shaped like a grader)."""
    result = Calibration(name, rows)
    for _ in range(runs):
        grades = []
        for row in rows:
            case = Case(row.id, "", row.question, criteria=row.criteria)
            try:
                grades.append(grader(case, row.answer))
            except ValueError as error:
                # The judge gave no verdict (cut off or declined). Count it as a fail and say so.
                grades.append(Grade("judge", False, f"{NO_VERDICT}: {error}"))
        result.runs.append(grades)
    return result


BASELINES: dict[str, Callable[[Case, str], Grade]] = {
    "pass": lambda case, answer: Grade("judge", True, "this baseline passes every answer"),
    "fail": lambda case, answer: Grade("judge", False, "this baseline fails every answer"),
}


def save(result: Calibration, path: str) -> None:
    with Path(path).open("w", encoding="utf-8") as f:
        for i, row in enumerate(result.rows):
            out = {
                "id": row.id,
                "label": row.label,
                "verdicts": ["pass" if run[i].passed else "fail" for run in result.runs],
                "reasoning": [run[i].reason for run in result.runs],
            }
            f.write(json.dumps(out, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure a judge against labelled answers.")
    parser.add_argument("--judge", default="judge/v1", metavar="NAME/VERSION")
    parser.add_argument(
        "--baseline", choices=sorted(BASELINES), help="no model: pass (or fail) all"
    )
    parser.add_argument("--data", default=str(DEFAULT))
    parser.add_argument("--runs", type=int, default=1, help="grade every answer this many times")
    parser.add_argument("--save", metavar="PATH", help="write every verdict and its reasoning")
    parser.add_argument("--show", metavar="ID", help="print one labelled answer and the verdicts")
    parser.add_argument("--ledger", metavar="PATH", help="append every model call as a JSON line")
    args = parser.parse_args()

    rows = load_labelled(args.data)
    if args.baseline:
        result = calibrate(rows, BASELINES[args.baseline], name=f"baseline: {args.baseline} all")
    else:
        llm = get_provider()
        if llm.name == "fake":
            sys.exit(
                "a judge needs a real provider: the fake provider cannot grade an answer.\n"
                "With no key, try `--baseline pass`, or replay the recorded run with "
                "DESKMATE_REPLAY=replay."
            )
        if args.ledger:
            from ..meter import MeteredProvider

            llm = MeteredProvider(llm, ledger_path=args.ledger)
        grader = judge(llm, system=judge_prompt(args.judge), max_tokens=JUDGE_MAX_TOKENS)
        result = calibrate(rows, grader, name=args.judge, runs=args.runs)

    if args.save:
        save(result, args.save)
    if args.show:
        index = next((i for i, row in enumerate(rows) if row.id == args.show), None)
        if index is None:
            sys.exit(f"no labelled answer with id {args.show!r}")
        row = rows[index]
        print(f"Q: {row.question}\n\ncriteria: {row.criteria}\n\nA: {row.answer}\n")
        print(f"reference  {row.label}  {row.reason}  [{row.source}]")
        for run in result.runs:
            print(f"judge      {'pass' if run[index].passed else 'fail'}  {run[index].reason}")
    else:
        print(result.report())


if __name__ == "__main__":
    main()
