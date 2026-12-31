"""Run every case through the system, grade each answer, and report a pass rate."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from ..llm.types import Completion, Usage
from ..models import cost_usd
from .dataset import Case
from .graders import Grade

Grader = Callable[[Case, str], Grade]


@dataclass
class CaseResult:
    case: Case
    answer: str
    grades: list[Grade]

    @property
    def passed(self) -> bool:
        return all(g.passed for g in self.grades)


@dataclass
class Report:
    results: list[CaseResult] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    cost: float | None = 0.0

    @property
    def passed(self) -> int:
        return sum(r.passed for r in self.results)

    @property
    def pass_rate(self) -> float:
        return self.passed / len(self.results) if self.results else 0.0

    def by_kind(self) -> dict[str, tuple[int, int]]:
        out: dict[str, tuple[int, int]] = {}
        for r in self.results:
            done, total = out.get(r.case.kind, (0, 0))
            out[r.case.kind] = (done + r.passed, total + 1)
        return out

    def table(self) -> str:
        lines = [f"{'case':<25} {'kind':<7} result  failed graders"]
        for r in self.results:
            failed = "; ".join(f"{g.grader} ({g.reason})" for g in r.grades if not g.passed)
            lines.append(
                f"{r.case.id:<25} {r.case.kind:<7} {'pass' if r.passed else 'FAIL':<7} {failed}"
            )
        lines.append("")
        for kind, (done, total) in sorted(self.by_kind().items()):
            lines.append(f"{kind:<7} {done}/{total}")
        lines.append(f"total   {self.passed}/{len(self.results)} = {self.pass_rate:.0%}")
        lines.append(f"tokens  {self.usage.input_tokens} in, {self.usage.output_tokens} out")
        if self.cost is not None:
            lines.append(f"cost    ${self.cost:.4f} (system under test only)")
        return "\n".join(lines)


def run(
    cases: list[Case],
    system: Callable[[str], Completion],
    graders: list[Grader],
) -> Report:
    """`system` is the thing under test: it takes a question and returns a Completion."""
    report = Report()
    for case in cases:
        completion = system(case.question)
        grades = [grader(case, completion.text) for grader in graders]
        report.results.append(CaseResult(case, completion.text, grades))
        report.usage.input_tokens += completion.usage.input_tokens
        report.usage.output_tokens += completion.usage.output_tokens
        report.usage.cached_input_tokens += completion.usage.cached_input_tokens
        price = cost_usd(completion.provider, completion.model, completion.usage)
        report.cost = None if price is None or report.cost is None else report.cost + price
    return report
