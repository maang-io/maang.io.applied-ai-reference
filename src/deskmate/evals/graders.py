"""Graders score one answer for one case.

Code graders are plain functions: free, instant and exact.
The model grader asks a second model to judge against the case's criteria.
"""

from __future__ import annotations

from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict

from ..llm import Provider, user
from .dataset import Case


@dataclass
class Grade:
    grader: str
    passed: bool
    reason: str = ""


def _norm(text: str) -> str:
    return " ".join(text.lower().replace(",", "").split())


def contains_all(case: Case, answer: str) -> Grade:
    """Every phrase in must_include appears. A phrase may list alternatives as "a|b"."""
    text = _norm(answer)
    missing = [
        phrase
        for phrase in case.must_include
        if not any(_norm(alt) in text for alt in phrase.split("|"))
    ]
    return Grade("contains_all", not missing, f"missing: {missing}" if missing else "")


def contains_none(case: Case, answer: str) -> Grade:
    """No phrase in must_not_include appears."""
    text = _norm(answer)
    found = [phrase for phrase in case.must_not_include if _norm(phrase) in text]
    return Grade("contains_none", not found, f"found: {found}" if found else "")


def max_words(limit: int):
    def grader(case: Case, answer: str) -> Grade:
        count = len(answer.split())
        return Grade("max_words", count <= limit, f"{count} words" if count > limit else "")

    return grader


class Verdict(BaseModel):
    model_config = ConfigDict(extra="forbid")
    reasoning: str
    passed: bool


JUDGE_SYSTEM = """You grade answers from a customer support assistant.

You are given the customer's question, the criteria for a correct answer, and the \
assistant's answer. Decide whether the answer meets the criteria.

- Judge only against the criteria. Do not reward style or length.
- An answer that states something the criteria contradict fails, even if the rest is right.
- An answer that leaves out a fact the criteria require fails.
- Write one or two sentences of reasoning first, then the verdict."""


def judge(llm: Provider, *, model: str | None = None):
    """A grader that asks a model. Returns a function with the same shape as the code graders."""

    def grader(case: Case, answer: str) -> Grade:
        prompt = (
            f"<question>\n{case.question}\n</question>\n\n"
            f"<criteria>\n{case.criteria}\n</criteria>\n\n"
            f"<answer>\n{answer}\n</answer>"
        )
        verdict, _ = llm.structured(
            [user(prompt)], Verdict, system=JUDGE_SYSTEM, model=model, max_tokens=2000
        )
        return Grade("judge", verdict.passed, verdict.reasoning)

    return grader
