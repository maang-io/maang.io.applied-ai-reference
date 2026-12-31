"""Find the chunks for a question: keyword search, vector search, a hybrid, and a reranker.

    retriever = Retriever(index, embedder, Retrieval(method="hybrid", rerank="local"))
    hits = retriever.search("What does E42 mean?", k=5)

The hybrid is reciprocal rank fusion (RRF): each search gives a ranked list, and a chunk
scores 1 / (60 + rank) in each list it appears in. Only ranks are used, so the two searches'
scores never have to be put on one scale.

The reranker reads the question with each of the first `candidates` chunks and orders them
again. It only reorders: a chunk the first search did not return cannot be recovered.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from pydantic import BaseModel, ConfigDict

from ..llm import Provider, user
from ..llm.embeddings import Embedder
from ..llm.rerank import Reranker
from ..search import Passage, cosine_scores, keyword_rank
from .chunking import Chunk
from .index import RagIndex

METHODS = ("keyword", "vector", "hybrid")


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


def keyword_search(index: RagIndex, question: str) -> list[Hit]:
    """BM25 from the semantic search lab, over each chunk's indexed text."""
    passages = [Passage(id=c.id, doc=c.doc, text=c.indexed) for c in index.chunks]
    return [Hit(index.chunk(p.id), score) for p, score in keyword_rank(passages, question)]


def vector_search(index: RagIndex, question: str, embedder: Embedder) -> list[Hit]:
    vector = np.asarray(embedder.embed([question])[0], dtype=np.float32)
    scores = cosine_scores(index.matrix, vector)
    order = np.argsort(-scores, kind="stable")
    return [Hit(index.chunks[i], float(scores[i])) for i in order]


def fuse(rankings: list[list[Hit]], k: int = 60, depth: int = 50) -> list[Hit]:
    """Reciprocal rank fusion of several ranked lists. Reads the first `depth` of each."""
    scores: dict[str, float] = {}
    chunks: dict[str, Chunk] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking[:depth], start=1):
            scores[hit.chunk.id] = scores.get(hit.chunk.id, 0.0) + 1.0 / (k + rank)
            chunks[hit.chunk.id] = hit.chunk
    ordered = sorted(scores, key=lambda chunk_id: -scores[chunk_id])
    return [Hit(chunks[chunk_id], scores[chunk_id]) for chunk_id in ordered]


def rerank(reranker: Reranker, question: str, hits: list[Hit]) -> list[Hit]:
    """Order `hits` again by the reranker's score."""
    if not hits:
        return []
    scores = reranker.score(question, [h.chunk.indexed for h in hits])
    paired = sorted(zip(hits, scores, strict=True), key=lambda pair: -pair[1])
    return [Hit(hit.chunk, float(score)) for hit, score in paired]


@dataclass(frozen=True)
class Retrieval:
    """One retrieval configuration."""

    method: str = "hybrid"  # keyword | vector | hybrid
    rerank: str = "none"  # none, or the reranker's name: local | fake | llm
    candidates: int = 20  # how many chunks the reranker reads

    def __post_init__(self) -> None:
        if self.method not in METHODS:
            raise ValueError(f"unknown method {self.method!r}; choose one of {METHODS}")

    @property
    def label(self) -> str:
        return self.method + (f"+rerank-{self.rerank}" if self.rerank != "none" else "")


@dataclass
class Retriever:
    index: RagIndex
    embedder: Embedder | None  # not needed for method "keyword"
    config: Retrieval = field(default_factory=Retrieval)
    reranker: Reranker | None = None
    seconds: dict[str, float] = field(default_factory=dict)  # time spent in each stage

    def _timed(self, stage: str, started: float) -> None:
        self.seconds[stage] = self.seconds.get(stage, 0.0) + time.perf_counter() - started

    def first_stage(self, question: str) -> list[Hit]:
        rankings = []
        if self.config.method in ("keyword", "hybrid"):
            started = time.perf_counter()
            rankings.append(keyword_search(self.index, question))
            self._timed("keyword", started)
        if self.config.method in ("vector", "hybrid"):
            started = time.perf_counter()
            rankings.append(vector_search(self.index, question, self.embedder))
            self._timed("vector", started)
        return rankings[0] if len(rankings) == 1 else fuse(rankings)

    def search(self, question: str, k: int = 5) -> list[Hit]:
        hits = self.first_stage(question)
        if self.config.rerank != "none":
            if self.reranker is None:
                raise ValueError(f"rerank={self.config.rerank!r} needs a reranker")
            started = time.perf_counter()
            hits = rerank(self.reranker, question, hits[: self.config.candidates])
            self._timed("rerank", started)
        return hits[:k]


# -- a chat model as the reranker -------------------------------------------------


class Ranking(BaseModel):
    model_config = ConfigDict(extra="forbid")
    order: list[int]


RERANK_SYSTEM = """You order help centre passages by how well they answer a customer's question.

You are given the question and numbered passages. Return the numbers of the passages that \
help answer the question, best first. Leave out passages that do not help. If none helps, \
return an empty list."""


class LLMReranker:
    """Asks the chat model to order the passages: one call per question.

    It needs no extra model, but every question now costs a model call before the answer
    is written. Wrap `llm` in a MeteredProvider to see what that costs.
    """

    name = "llm"

    def __init__(self, llm: Provider, model: str | None = None, max_tokens: int = 2000):
        self.llm, self.model, self.max_tokens = llm, model, max_tokens

    def score(self, query: str, texts: list[str]) -> list[float]:
        numbered = "\n\n".join(
            f'<passage number="{n}">\n{text}\n</passage>' for n, text in enumerate(texts, start=1)
        )
        prompt = f"<question>\n{query}\n</question>\n\n{numbered}"
        ranking, _ = self.llm.structured(
            [user(prompt)],
            Ranking,
            system=RERANK_SYSTEM,
            model=self.model,
            max_tokens=self.max_tokens,
        )
        # Listed passages score by position; the rest keep their first-stage order below them.
        scores = [-float(n) for n in range(1, len(texts) + 1)]
        for position, number in enumerate(dict.fromkeys(ranking.order)):
            if 1 <= number <= len(texts):
                scores[number - 1] = float(len(texts) - position)
        return scores
