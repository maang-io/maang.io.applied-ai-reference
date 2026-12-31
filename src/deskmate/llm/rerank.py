"""Rerankers are a separate interface, like embeddings: a model that scores (question, text) pairs.

An embedding model reads the question and the passage separately and compares two vectors.
A reranker (a "cross-encoder") reads the two together and gives one relevance score. That is
slower, so it is used on a short list that a faster search has already found.
"""

from __future__ import annotations

import os
import re
from typing import Protocol

from ..models import catalog


class Reranker(Protocol):
    name: str

    def score(self, query: str, texts: list[str]) -> list[float]:
        """One score per text. Higher means more relevant to the query."""
        ...


class LocalReranker:
    """A small cross-encoder that runs on your own CPU, through the same optional library
    as the local embedder:  uv sync --group local-embed

    The first use downloads the model named under `rerankers.local` in models.yml.
    `local_files_only=True` refuses to download.
    """

    name = "local"

    def __init__(self, model: str | None = None, local_files_only: bool = False):
        try:
            from fastembed.rerank.cross_encoder import TextCrossEncoder  # optional dependency
        except ImportError as error:
            raise RuntimeError(
                "RERANK_PROVIDER=local needs the fastembed library. "
                "Install it with:  uv sync --group local-embed"
            ) from error
        self.model = model or catalog()["rerankers"]["local"]["model"]
        self._model = TextCrossEncoder(self.model, local_files_only=local_files_only)

    def score(self, query: str, texts: list[str]) -> list[float]:
        return [float(s) for s in self._model.rerank(query, texts)]


class FakeReranker:
    """The share of the query's words that the text contains. A baseline, not a model."""

    name = "fake"

    def score(self, query: str, texts: list[str]) -> list[float]:
        wanted = set(re.findall(r"[a-z0-9]+", query.lower()))
        out = []
        for text in texts:
            found = wanted & set(re.findall(r"[a-z0-9]+", text.lower()))
            out.append(len(found) / len(wanted) if wanted else 0.0)
        return out


def get_reranker(name: str | None = None) -> Reranker:
    name = name or os.environ.get("RERANK_PROVIDER", "local")
    if name == "local":
        return LocalReranker()
    if name == "fake":
        return FakeReranker()
    raise ValueError(f"unknown reranker {name!r}; choose 'local' or 'fake'")
