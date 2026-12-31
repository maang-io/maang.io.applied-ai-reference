"""An eval dataset is a file of cases. One line of JSON per case."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Case:
    id: str
    kind: str  # normal | edge | trap in support-v0; support-v1 adds more (see its README)
    question: str
    # What a good answer must say, in words a person would check for.
    must_include: list[str] = field(default_factory=list)
    must_not_include: list[str] = field(default_factory=list)
    # The rubric the model grader reads: what makes an answer correct for this case.
    criteria: str = ""
    # Where the case came from: ticket | earlier-lab | written | synthetic. Empty in support-v0.
    source: str = ""
    # dev: the cases you look at while you change the system. heldout: the cases you do not.
    split: str = ""


SPLITS = ("dev", "heldout")


def load_cases(path: str | Path, split: str | None = None) -> list[Case]:
    """Every case in the file, or only the cases of one split ("dev" or "heldout")."""
    if split is not None and split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; choose one of {SPLITS}")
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
    if split is None:
        return cases
    chosen = [c for c in cases if c.split == split]
    if not chosen:
        raise ValueError(f"{path}: no case has split {split!r}")
    return chosen


def assign_splits(ids_by_kind: dict[str, list[str]], heldout_every: int = 3) -> dict[str, str]:
    """A fixed split: within each kind, order the ids by a hash and hold out every third one.

    A hash of the id (not `random`) gives the same split on every machine. Splitting within
    each kind keeps every kind in both sets. Write the result into each case's `split` field:
    the loader reads the field, so a case does not change sets when you add cases later.
    """
    split: dict[str, str] = {}
    for ids in ids_by_kind.values():
        ordered = sorted(ids, key=lambda i: hashlib.sha256(i.encode()).hexdigest())
        for position, case_id in enumerate(ordered):
            held = position % heldout_every == heldout_every - 1
            split[case_id] = "heldout" if held else "dev"
    return split
