"""The eval of the whole pipeline: retrieve, answer, grade, and report each stage separately.

Two numbers, kept apart:

    recall@5   did the search put what the question needs in the five passages? (no model)
    faithful   of the answers given, how many say only what their cited passages say? (a judge)

and around them: the citation check, whether the answer is correct, and how often DeskMate
declined when it should and when it should not.

A wrong answer with recall@5 = 0 is a retrieval failure: the model never saw the text.
A wrong answer with recall@5 = 1 is a generation failure: it saw the text and still got it
wrong. The two are fixed in different places, so they are counted in different columns.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from ..evals import stats
from ..evals.graders import Grade
from ..llm import Provider
from ..llm.embeddings import Embedder
from ..llm.rerank import Reranker
from ..models import cost_usd
from .answer import Reply, answer, article_chunks
from .chunking import Chunking
from .corpus import Article, load_corpus
from .grounding import FaithfulnessJudge, citation_check, correct, faithful
from .index import RagIndex, build
from .questions import Question, need_ranks, recall_at
from .retrieve import Hit, Retrieval, Retriever


@dataclass(frozen=True)
class Config:
    """One version of DeskMate v2: how it chunks, how it searches, and which prompt it uses."""

    name: str
    chunking: Chunking = Chunking("titled", 100)
    retrieval: Retrieval = Retrieval("hybrid", rerank="local")
    prompt: str = "rag/v1"
    k: int = 5
    stuffed: bool = False  # no retrieval: every article in the prompt

    def describe(self) -> str:
        if self.stuffed:
            return f"{self.name}: every article in the prompt, prompt {self.prompt}"
        return (
            f"{self.name}: chunks {self.chunking.label}, search {self.retrieval.label}, "
            f"top {self.k}, prompt {self.prompt}"
        )


CONFIGS = {
    c.name: c
    for c in [
        # Where the lab starts: small fixed chunks, vectors only, a prompt with no rules.
        Config("start", Chunking("fixed", 50), Retrieval("vector"), "rag/loose"),
        # Reference change 1 (raises recall@5): only the chunking changes.
        Config("chunks", Chunking("titled", 100), Retrieval("vector"), "rag/loose"),
        # Reference change 2 (raises faithfulness): only the prompt changes.
        Config("grounded", Chunking("fixed", 50), Retrieval("vector"), "rag/v1"),
        # Both changes, plus keyword search and the reranker.
        Config("final", Chunking("titled", 100), Retrieval("hybrid", rerank="local"), "rag/v1"),
        # DeskMate v0's approach on the larger help centre.
        Config("stuffed", prompt="rag/v1", stuffed=True),
    ]
}


@dataclass
class Pipeline:
    config: Config
    articles: list[Article]
    index: RagIndex | None = None
    retriever: Retriever | None = None

    @classmethod
    def make(
        cls,
        config: Config,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
        articles: list[Article] | None = None,
    ) -> Pipeline:
        articles = load_corpus() if articles is None else articles
        if config.stuffed:
            return cls(config, articles)
        index = build(articles, config.chunking, embedder)
        return cls(config, articles, index, Retriever(index, embedder, config.retrieval, reranker))

    def retrieve(self, question: str, k: int | None = None) -> list[Hit]:
        if self.config.stuffed:
            return [Hit(chunk, 0.0) for chunk in article_chunks(self.articles)]
        return self.retriever.search(question, k or self.config.k)

    def reply(self, llm: Provider, question: str) -> Reply:
        return answer(llm, question, self.retrieve(question), prompt=self.config.prompt)


# -- one run --------------------------------------------------------------------


def grade(
    question: Question, reply: Reply, judge: FaithfulnessJudge | None, recall5: float | None
) -> dict:
    """One row of a saved run: the answer, what it was built from, and every grade."""
    grades: list[Grade] = [citation_check(reply), correct(question, reply)]
    verdict = faithful(reply, question.question, judge) if judge else None
    if verdict is not None:
        grades.append(verdict)
    completion = reply.completion
    price = cost_usd(completion.provider, completion.model, completion.usage) if completion else 0
    return {
        "id": question.id,
        "kind": question.kind,
        "question": question.question,
        "answerable": question.answerable,
        "answer": reply.answer,
        "abstain": reply.abstain,
        "citations": reply.citations,
        "retrieved": [c.id for c in reply.retrieved] if len(reply.retrieved) <= 20 else "all",
        "recall@5": recall5,
        "passed": all(g.passed for g in grades),
        "grades": [{"grader": g.grader, "passed": g.passed, "reason": g.reason} for g in grades],
        "input_tokens": completion.usage.input_tokens if completion else 0,
        "output_tokens": completion.usage.output_tokens if completion else 0,
        "cost_usd": price,
        "latency_s": round(completion.latency_s, 3) if completion else 0.0,
    }


def run(
    pipeline: Pipeline,
    llm: Provider,
    questions: list[Question],
    judge: FaithfulnessJudge | None = None,
) -> list[dict]:
    rows = []
    for question in questions:
        hits = pipeline.retrieve(question.question)
        recall5 = None
        if question.answerable and not pipeline.config.stuffed:
            recall5 = recall_at(need_ranks(question, hits), 5)
        reply = answer(llm, question.question, hits, prompt=pipeline.config.prompt)
        rows.append(grade(question, reply, judge, recall5))
    return rows


def save(rows: list[dict], path: str | Path) -> None:
    with Path(path).open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


# -- the numbers -----------------------------------------------------------------


def _grade(row: dict, grader: str) -> bool | None:
    return next((g["passed"] for g in row["grades"] if g["grader"] == grader), None)


def metric(row: dict, name: str) -> float | None:
    """One row's score on one measure, or None when the measure does not apply to the row."""
    if name == "recall@5":
        return row["recall@5"]
    if name == "faithful":  # of the answers given
        return None if row["abstain"] else _float(_grade(row, "faithful"))
    if name in ("correct", "citations"):
        return _float(_grade(row, name))
    if name == "declined-should":  # questions the help centre does not answer
        return None if row["answerable"] else float(row["abstain"])
    if name == "declined-should-not":  # over-refusal
        return float(row["abstain"]) if row["answerable"] else None
    raise ValueError(f"unknown metric {name!r}; choose one of {METRICS}")


def _float(value: bool | None) -> float | None:
    return None if value is None else float(value)


METRICS = (
    "recall@5",
    "faithful",
    "citations",
    "correct",
    "declined-should",
    "declined-should-not",
)


def tally(rows: list[dict], name: str) -> tuple[float, int]:
    """The sum of a measure over the rows it applies to, and how many rows that is."""
    values = [v for v in (metric(row, name) for row in rows) if v is not None]
    return sum(values), len(values)


def _share(done: float, total: int) -> str:
    if total == 0:
        return "-"
    count = f"{done:g}/{total}"
    return f"{count:<9}{done / total:>5.0%}"


LABELS = {
    "recall@5": "recall@5",
    "faithful": "faithful",
    "citations": "citation check",
    "correct": "correct",
    "declined-should": "declined, should",
    "declined-should-not": "declined, should not",
}
NOTES = {
    "recall@5": "retrieval: what the question needs is in the passages",
    "faithful": "of the answers given: every statement is in a cited passage",
    "citations": "cites something that was retrieved, or declines and cites nothing",
    "correct": "says what the reference answer says, or declines when it should",
    "declined-should": "questions the help centre does not answer",
    "declined-should-not": "over-refusal: the help centre has the answer",
}


def summary(rows: list[dict]) -> str:
    """One run: each measure, then tokens, cost and time per answer."""
    answerable = sum(row["answerable"] for row in rows)
    lines = [
        f"questions  {len(rows)}  ({answerable} the help centre answers, "
        f"{len(rows) - answerable} it does not)",
        "",
    ]
    for name in METRICS:
        done, total = tally(rows, name)
        if total:
            lines.append(f"{LABELS[name]:<22}{_share(done, total)}   {NOTES[name]}")
    calls = [row for row in rows if row["input_tokens"]]
    if calls:
        n = len(calls)
        lines += [
            "",
            f"per answer ({n} model calls)",
            f"  input tokens   {sum(r['input_tokens'] for r in calls) / n:,.0f}",
            f"  output tokens  {sum(r['output_tokens'] for r in calls) / n:,.0f}",
            f"  cost           ${sum(r['cost_usd'] or 0 for r in calls) / n:.6f}",
            f"  time           {sum(r['latency_s'] for r in calls) / n:.2f}s",
        ]
    return "\n".join(lines)


def failures(rows: list[dict]) -> str:
    """Each row that failed a grader, split by where it went wrong."""
    lines = []
    for row in rows:
        failed = [g for g in row["grades"] if not g["passed"]]
        if not failed:
            continue
        recall = row["recall@5"]
        where = "" if recall is None else f"  recall@5 {recall:g}"
        lines.append(f"{row['id']:<15}{', '.join(g['grader'] for g in failed)}{where}")
        lines.append(f"{'':<15}Q: {row['question']}")
        lines.append(f"{'':<15}A: {row['answer']}  {row['citations']}")
        for g in failed:
            if g["reason"]:
                lines.append(f"{'':<15}{g['grader']}: {g['reason']}")
    return "\n".join(lines)


def runs_summary(runs: list[list[dict]]) -> str:
    """Repeated runs of one version: each measure per run, then the mean and the range."""
    head = f"{'':<22}" + "".join(f"{f'run {i}':>9}" for i in range(1, len(runs) + 1))
    lines = [head + f"{'mean':>8}   range"]
    for name in METRICS:
        cells, rates = [], []
        for rows in runs:
            done, total = tally(rows, name)
            cells.append(f"{done:g}/{total}" if total else "-")
            if total:
                rates.append(done / total)
        if not rates:
            continue
        s = stats.summarise(rates)
        lines.append(
            f"{LABELS[name]:<22}"
            + "".join(f"{c:>9}" for c in cells)
            + f"{s.mean:>8.1%}   {s.low:.1%} to {s.high:.1%}"
        )
    calls = [row for rows in runs for row in rows if row["input_tokens"]]
    if calls:
        n = len(calls)
        lines += [
            "",
            f"per answer, over {n} model calls: "
            f"{sum(r['input_tokens'] for r in calls) / n:,.0f} tokens in, "
            f"{sum(r['output_tokens'] for r in calls) / n:,.0f} out, "
            f"${sum(r['cost_usd'] or 0 for r in calls) / n:.6f}, "
            f"{sum(r['latency_s'] for r in calls) / n:.2f}s",
        ]
    return "\n".join(lines)


def question_scores(runs: list[list[dict]], name: str) -> dict[str, float]:
    """For each question, its mean score on a measure over the runs where the measure applies."""
    values: dict[str, list[float]] = {}
    for rows in runs:
        for row in rows:
            value = metric(row, name)
            if value is not None:
                values.setdefault(row["id"], []).append(value)
    return {question_id: stats.mean(v) for question_id, v in values.items()}


def run_rates(runs: list[list[dict]], name: str) -> list[float]:
    rates = []
    for rows in runs:
        done, total = tally(rows, name)
        if total:
            rates.append(done / total)
    return rates


def compare(a: list[list[dict]], b: list[list[dict]], name: str) -> str:
    """Two versions on the same questions, on one measure, with `stats.paired`.

    It also prints each version's rate in every run. A difference that is smaller than the
    gap between two runs of the same version is not a result.
    """
    sa, sb = question_scores(a, name), question_scores(b, name)
    result = stats.paired(sa, sb)
    lines = [f"measure  {LABELS[name]}  ({NOTES[name]})"]
    for label, runs in (("A", a), ("B", b)):
        rates = run_rates(runs, name)
        s = stats.summarise(rates)
        each = "  ".join(f"{r:.1%}" for r in rates)
        spread = f"range {s.low:.1%} to {s.high:.1%}" if len(rates) > 1 else "one run"
        lines.append(f"{label}  {len(runs)} run(s): {each}   mean {s.mean:.1%}, {spread}")
    lines += [
        "",
        f"questions compared  {result.cases}  (those the measure applies to in both)",
        f"mean per question   A {result.mean_a:.1%}, B {result.mean_b:.1%}, "
        f"difference (B - A) {result.difference * 100:+.1f} points",
        f"B better            {len(result.better)}",
        f"B worse             {len(result.worse)}",
        f"same                {result.same}",
        f"sign test           p = {result.p_value:.3f}  "
        f"({len(result.better)} against {len(result.worse)} among the questions that changed)",
    ]
    for title, ids in (("B better:", result.better), ("B worse:", result.worse)):
        if ids:
            lines.append("")
            lines.append(f"{title:<20}{'A':>6}{'B':>6}")
            lines.extend(f"  {i:<18}{sa[i]:>6.2f}{sb[i]:>6.2f}" for i in ids)
    return "\n".join(lines)


def blame(runs: list[list[dict]]) -> str:
    """Where the wrong answers came from: the search, or the model.

    Only questions the help centre answers are counted, over every run given. A row is
    "retrieved" when everything the question needs was in its five passages.
    """
    cells = {(found, right): 0 for found in (True, False) for right in (True, False)}
    for rows in runs:
        for row in rows:
            if row["answerable"] and row["recall@5"] is not None:
                cells[(row["recall@5"] == 1.0, bool(_grade(row, "correct")))] += 1
    total = sum(cells.values())
    if not total:
        return "no rows with a recall@5 (a stuffed run has no retrieval to blame)"
    return "\n".join(
        [
            f"{total} answers to questions the help centre answers, over {len(runs)} run(s)",
            "",
            f"{'':<34}{'correct':>9}{'not correct':>13}",
            f"{'everything needed was retrieved':<34}{cells[(True, True)]:>9}"
            f"{cells[(True, False)]:>13}   <- the model had the text: generation",
            f"{'something needed was missing':<34}{cells[(False, True)]:>9}"
            f"{cells[(False, False)]:>13}   <- the model never saw it: retrieval",
        ]
    )
