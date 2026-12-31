"""Graders for a grounded answer: a citation check in code, and a faithfulness judge.

The citation check is free and exact, and it only looks at the ids: did the answer cite
something, and was everything it cited really retrieved? It cannot tell whether the cited
passage says what the answer says. That is the faithfulness judge's job, and a judge is a
model, so it is measured against labelled answers before it is trusted (`calibration`).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ..evals.calibrate import Calibration, Labelled, calibrate
from ..evals.dataset import Case
from ..evals.graders import Grade, Verdict, contains_all, contains_none
from ..llm import Provider, user
from ..prompts import load_prompt
from .answer import Reply, format_passages
from .chunking import Chunk
from .questions import Question

CALIBRATION = (
    Path(__file__).resolve().parents[3] / "data" / "rag" / "faithfulness-calibration.jsonl"
)
DEFAULT_JUDGE = "judge/faithful-v1"
JUDGE_MAX_TOKENS = 8000


def citation_check(reply: Reply) -> Grade:
    """An answer cites at least one passage, and only passages that were retrieved.

    An answer that declines must cite nothing. An id that was not retrieved is an invented
    citation: the model made up a source, or copied an id from the text of a passage.
    """
    retrieved = {c.id for c in reply.retrieved}
    invented = [i for i in reply.citations if i not in retrieved]
    if invented:
        return Grade("citations", False, f"cited but not retrieved: {invented}")
    if reply.abstain:
        ok = not reply.citations
        return Grade("citations", ok, "" if ok else "declined, but cited a passage")
    if not reply.citations:
        return Grade("citations", False, "answered without citing a passage")
    return Grade("citations", True, "")


def correct(question: Question, reply: Reply) -> Grade:
    """The answer says what the reference answer says, by the phrases listed with the question.

    For a question the help centre does not answer, the correct reply is to decline.
    """
    if not question.answerable:
        return Grade("correct", reply.abstain, "" if reply.abstain else "answered; should decline")
    if reply.abstain:
        return Grade("correct", False, "declined; the help centre has the answer")
    case = Case(
        question.id,
        question.kind,
        question.question,
        must_include=list(question.must_include),
        must_not_include=list(question.must_not_include),
    )
    grades = [contains_all(case, reply.answer), contains_none(case, reply.answer)]
    reason = "; ".join(g.reason for g in grades if not g.passed)
    return Grade("correct", all(g.passed for g in grades), reason)


FaithfulnessJudge = Callable[[str, str, str], Grade]  # question, passages, answer


def judge_system(label: str = DEFAULT_JUDGE) -> str:
    name, _, version = label.partition("/")
    return load_prompt(name, version or None).render()


def faithfulness_judge(
    llm: Provider,
    *,
    system: str | None = None,
    model: str | None = None,
    max_tokens: int = JUDGE_MAX_TOKENS,
) -> FaithfulnessJudge:
    """A grader that asks a model: is every statement in the answer supported by the passages?"""
    system = system or judge_system()

    def grader(question: str, passages: str, answer: str) -> Grade:
        prompt = (
            f"<question>\n{question}\n</question>\n\n"
            f"<passages>\n{passages}\n</passages>\n\n"
            f"<answer>\n{answer}\n</answer>"
        )
        verdict, _ = llm.structured(
            [user(prompt)], Verdict, system=system, model=model, max_tokens=max_tokens
        )
        return Grade("faithful", verdict.passed, verdict.reasoning)

    return grader


def faithful(reply: Reply, question: str, judge: FaithfulnessJudge) -> Grade | None:
    """Judge one reply against the passages it cites. None: it declined, so nothing to judge.

    An answer that cites nothing it retrieved has no support to check, so it fails without
    a model call.
    """
    if reply.abstain:
        return None
    cited = reply.cited()
    if not cited:
        return Grade("faithful", False, "no retrieved passage is cited, so nothing supports it")
    try:
        return judge(question, format_passages(cited), reply.answer)
    except ValueError as error:  # the judge gave no verdict (cut off or declined)
        return Grade("faithful", False, f"no verdict: {error}")


# -- calibrating the judge --------------------------------------------------------


@dataclass
class LabelledAnswer:
    """One answer with the passages it cites and a reference label: pass means faithful."""

    id: str
    question: str
    passages: list[dict]  # each {"id": ..., "text": ...}
    answer: str
    label: str
    reason: str = ""
    source: str = ""

    def as_labelled(self) -> Labelled:
        """The shape `deskmate.evals.calibrate` reads. The passages go where the criteria were."""
        chunks = [
            Chunk(id=p["id"], doc=p["id"].partition("#")[0], text=p["text"]) for p in self.passages
        ]
        return Labelled(
            id=self.id,
            question=self.question,
            criteria=format_passages(chunks),
            answer=self.answer,
            label=self.label,
            reason=self.reason,
            source=self.source,
        )


def load_labelled_answers(path: Path = CALIBRATION) -> list[LabelledAnswer]:
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = LabelledAnswer(**json.loads(line))
            if row.label not in ("pass", "fail"):
                raise ValueError(f"{path}: {row.id}: label must be pass or fail")
            rows.append(row)
    return rows


def calibration(
    judge: FaithfulnessJudge,
    rows: list[LabelledAnswer] | None = None,
    *,
    name: str = DEFAULT_JUDGE,
    runs: int = 1,
) -> Calibration:
    """Measure a faithfulness judge against the labelled answers, with the tools of the
    judge calibration lab: agreement, the 2 x 2 table, each disagreement."""
    rows = load_labelled_answers() if rows is None else rows
    return calibrate(
        [row.as_labelled() for row in rows],
        lambda case, answer: judge(case.question, case.criteria, answer),
        name=name,
        runs=runs,
    )
