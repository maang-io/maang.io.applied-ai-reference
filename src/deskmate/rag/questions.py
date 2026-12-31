"""The retrieval questions, and the two usual measures of a ranking: recall@k and MRR.

Each question in data/rag/questions.jsonl says which text answers it. The answer is given
as evidence, not as a chunk id: an article name and a short quote from it. A chunk is right
when it comes from that article and contains the quote. Chunk ids change every time the
chunking changes; the quote does not, so one set of labels measures every chunking.

    gold = [[A], [B, C]]    the question needs two things: A, and either B or C

recall@k  of the things a question needs, the share that is found in the first k chunks
MRR       1 / (the position of the first right chunk), averaged; 0 when none is returned

Questions of kind "none" have no gold: the help centre does not answer them. They are left
out of recall and MRR, and used later to test whether DeskMate declines.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from ..evals import stats
from .chunking import Chunk
from .retrieve import Hit

QUESTIONS = Path(__file__).resolve().parents[3] / "data" / "rag" / "questions.jsonl"
SPLITS = ("dev", "heldout")
DEPTH = 20  # how far down a ranking is read


@dataclass(frozen=True)
class Evidence:
    doc: str
    evidence: str


@dataclass(frozen=True)
class Question:
    id: str
    kind: str  # shared | paraphrase | exact | twin | newer | multi | none
    split: str
    question: str
    gold: tuple[tuple[Evidence, ...], ...]  # each inner tuple: any one of these will do
    answer: str = ""  # a reference answer, for a person reading the results
    must_include: tuple[str, ...] = ()  # what a correct answer says ("a|b": either)
    must_not_include: tuple[str, ...] = ()

    @property
    def answerable(self) -> bool:
        return bool(self.gold)


def load_questions(path: Path = QUESTIONS, split: str | None = None) -> list[Question]:
    if split is not None and split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; choose one of {SPLITS}")
    questions = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        gold = tuple(tuple(Evidence(**alt) for alt in need) for need in row["gold"])
        questions.append(
            Question(
                id=row["id"],
                kind=row["kind"],
                split=row["split"],
                question=row["question"],
                gold=gold,
                answer=row.get("answer", ""),
                must_include=tuple(row.get("must_include", [])),
                must_not_include=tuple(row.get("must_not_include", [])),
            )
        )
    return [q for q in questions if split is None or q.split == split]


def normalise(text: str) -> str:
    return " ".join(text.replace("**", "").lower().split())


def contains(chunk: Chunk, evidence: Evidence) -> bool:
    return chunk.doc == evidence.doc and normalise(evidence.evidence) in normalise(chunk.text)


def need_ranks(question: Question, hits: list[Hit]) -> list[int | None]:
    """For each thing the question needs: the position of the first chunk that has it."""
    ranks: list[int | None] = []
    for need in question.gold:
        found = None
        for position, hit in enumerate(hits[:DEPTH], start=1):
            if any(contains(hit.chunk, alt) for alt in need):
                found = position
                break
        ranks.append(found)
    return ranks


def recall_at(ranks: list[int | None], k: int) -> float:
    return sum(1 for r in ranks if r is not None and r <= k) / len(ranks)


def reciprocal_rank(ranks: list[int | None]) -> float:
    found = [r for r in ranks if r is not None]
    return 1.0 / min(found) if found else 0.0


@dataclass
class RetrievalResult:
    question: Question
    ranks: list[int | None]
    top: list[str]  # the ids of the first five chunks

    def recall(self, k: int) -> float:
        return recall_at(self.ranks, k)

    @property
    def rr(self) -> float:
        return reciprocal_rank(self.ranks)


@dataclass
class RetrievalReport:
    label: str
    results: list[RetrievalResult] = field(default_factory=list)

    def recall(self, k: int, kind: str | None = None) -> float:
        chosen = [r for r in self.results if kind is None or r.question.kind == kind]
        return stats.mean([r.recall(k) for r in chosen]) if chosen else 0.0

    @property
    def mrr(self) -> float:
        return stats.mean([r.rr for r in self.results]) if self.results else 0.0

    def scores(self, k: int = 5) -> dict[str, float]:
        """recall@k for each question id: the input to `stats.paired`."""
        return {r.question.id: r.recall(k) for r in self.results}

    def rows(self) -> list[dict]:
        """One row per question, in the shape `deskmate.evals.stats` reads."""
        out = []
        for r in self.results:
            ranks = ", ".join("-" if rank is None else str(rank) for rank in r.ranks)
            out.append(
                {
                    "id": r.question.id,
                    "kind": r.question.kind,
                    "question": r.question.question,
                    "passed": r.recall(5) == 1.0,
                    "recall@1": r.recall(1),
                    "recall@5": r.recall(5),
                    "reciprocal_rank": r.rr,
                    "ranks": r.ranks,
                    "top": r.top,
                    "grades": [
                        {"grader": "recall@5", "passed": r.recall(5) == 1.0, "reason": ranks}
                    ],
                }
            )
        return out

    def misses(self, k: int = 5) -> str:
        lines = []
        for r in self.results:
            if r.recall(k) == 1.0:
                continue
            ranks = ", ".join("-" if rank is None else str(rank) for rank in r.ranks)
            lines.append(f'{r.question.id:<15}rank {ranks:<7}"{r.question.question}"')
            wanted = "; ".join(" or ".join(a.doc for a in need) for need in r.question.gold)
            lines.append(f"{'':<15}wanted {wanted}; got {', '.join(r.top[:k])}")
        return "\n".join(lines)


def evaluate(
    search: Callable[[str], list[Hit]], questions: list[Question], label: str = ""
) -> RetrievalReport:
    """Run every answerable question through `search` (which returns a ranking, best first)."""
    report = RetrievalReport(label)
    for question in questions:
        if not question.answerable:
            continue
        hits = search(question.question)
        report.results.append(
            RetrievalResult(question, need_ranks(question, hits), [h.chunk.id for h in hits[:5]])
        )
    return report
