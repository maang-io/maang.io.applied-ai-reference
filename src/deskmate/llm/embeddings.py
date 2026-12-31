"""Embeddings are a separate interface, because not every model provider offers them."""

from __future__ import annotations

import hashlib
import math
import os
import re
from typing import Protocol

from ..models import catalog


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class OpenAIEmbedder:
    name = "openai"

    def __init__(self, client=None, model: str | None = None):
        import openai

        self.client = client or openai.OpenAI()
        self.model = model or catalog()["embeddings"]["openai"]["model"]

    def embed(self, texts: list[str]) -> list[list[float]]:
        response = self.client.embeddings.create(model=self.model, input=texts)
        return [item.embedding for item in sorted(response.data, key=lambda d: d.index)]


class LocalEmbedder:
    """A small embedding model that runs on your own CPU. No key, nothing is sent anywhere.

    It needs the optional `fastembed` library:  uv sync --group local-embed
    The first use downloads the model named in models.yml (tens of megabytes) and keeps
    it in a cache folder. `local_files_only=True` refuses to download, which is how the
    tests find out whether the model is already on this machine.
    """

    name = "local"

    def __init__(self, model: str | None = None, local_files_only: bool = False):
        try:
            from fastembed import TextEmbedding  # imported here: an optional dependency
        except ImportError as error:
            raise RuntimeError(
                "EMBED_PROVIDER=local needs the fastembed library. "
                "Install it with:  uv sync --group local-embed"
            ) from error
        self.model = model or catalog()["embeddings"]["local"]["model"]
        self._model = TextEmbedding(self.model, local_files_only=local_files_only)

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self._model.embed(texts)]


class FakeEmbedder:
    """Hashes words into a fixed-size vector. Texts that share words land near each other.

    It knows nothing about meaning ("refund" and "money back" are unrelated to it),
    which makes it a useful baseline to compare a real embedding model against.
    """

    name = "fake"

    def __init__(self, dimensions: int = 256):
        self.dimensions = dimensions

    def embed(self, texts: list[str]) -> list[list[float]]:
        out = []
        for text in texts:
            vec = [0.0] * self.dimensions
            for word in re.findall(r"[a-z0-9]+", text.lower()):
                bucket = int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dimensions
                vec[bucket] += 1.0
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            out.append([v / norm for v in vec])
        return out


def get_embedder(name: str | None = None) -> Embedder:
    name = name or os.environ.get("EMBED_PROVIDER", "openai")
    if name == "openai":
        return OpenAIEmbedder()
    if name == "local":
        return LocalEmbedder()
    if name == "fake":
        return FakeEmbedder()
    raise ValueError(f"unknown embedder {name!r}; choose 'openai', 'local' or 'fake'")


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0
