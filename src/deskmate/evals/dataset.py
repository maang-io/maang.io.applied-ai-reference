"""An eval dataset is a file of cases. One line of JSON per case."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Case:
    id: str
    kind: str  # normal | edge | trap
    question: str
    # What a good answer must say, in words a person would check for.
    must_include: list[str] = field(default_factory=list)
    must_not_include: list[str] = field(default_factory=list)
    # The rubric the model grader reads: what makes an answer correct for this case.
    criteria: str = ""


def load_cases(path: str | Path) -> list[Case]:
    cases = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            cases.append(Case(**json.loads(line)))
        except (json.JSONDecodeError, TypeError) as err:
            raise ValueError(f"{path}:{number}: bad case: {err}") from err
    ids = [c.id for c in cases]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path}: duplicate case ids")
    return cases
