"""Embed the chunks, keep them in SQLite, and re-embed only what changed.

    index = build(articles, Chunking("titled", 100), embedder)      # in memory
    report = sync("rag.sqlite", articles, chunking, embedder)       # on disk, incremental
    index = open_store("rag.sqlite")

`sync` keeps a hash of every article. When it runs again, an article whose hash is the same
is left alone: its chunks and vectors stay as they are. Only new and changed articles are
split and embedded. If the chunking or the embedding model changed, everything is redone,
because vectors from two models (or chunks from two splitters) cannot be mixed.

`CachedEmbedder` is the offline path. data/rag/cache-local.sqlite holds the local model's
vector for every chunk and question the lab uses, so the experiments run with no model on
the machine. A text that is not in the file needs the model.
"""

from __future__ import annotations

import hashlib
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..llm.embeddings import Embedder, get_embedder
from ..llm.rerank import Reranker, get_reranker
from ..models import catalog
from ..search import SearchError, from_blob, model_name, to_blob
from .chunking import Chunk, Chunking
from .corpus import Article

CACHE_DIR = Path(__file__).resolve().parents[3] / "data" / "rag"


def saved_cache(provider: str) -> Path:
    return CACHE_DIR / f"cache-{provider}.sqlite"


# -- the saved vectors and scores ------------------------------------------------


def _key(model: str, *parts: str) -> str:
    return hashlib.sha256("\n".join((model, *parts)).encode("utf-8")).hexdigest()[:32]


class Cache:
    """A SQLite file of vectors and reranker scores, each under a hash of the model and text."""

    def __init__(self, path: Path, write: bool = False):
        self.path, self.write = Path(path), write
        if write:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path) if write or self.path.exists() else None
        if self.db is not None and write:
            self.db.executescript(
                "CREATE TABLE IF NOT EXISTS vectors (key TEXT PRIMARY KEY, vector BLOB NOT NULL);"
                "CREATE TABLE IF NOT EXISTS scores (key TEXT PRIMARY KEY, score REAL NOT NULL);"
            )

    def get(self, table: str, key: str):
        if self.db is None:
            return None
        column = "vector" if table == "vectors" else "score"
        row = self.db.execute(f"SELECT {column} FROM {table} WHERE key = ?", (key,)).fetchone()
        return row[0] if row else None

    def put(self, table: str, key: str, value) -> None:
        if self.write and self.db is not None:
            self.db.execute(f"INSERT OR REPLACE INTO {table} VALUES (?, ?)", (key, value))
            self.db.commit()


class CachedEmbedder:
    """An embedder that looks in the saved file first and loads the model only for a miss."""

    def __init__(self, provider: str, cache: Cache | None = None, inner: Embedder | None = None):
        self.name = provider
        self.model = model_name(provider)
        self.cache = cache
        self._inner = inner
        self.from_cache = 0  # texts answered from the file
        self.computed = 0  # texts the model had to embed

    def _model(self) -> Embedder:
        if self._inner is None:
            try:
                self._inner = get_embedder(self.name)
            except Exception as error:  # no library, no model file, no key
                raise SearchError(
                    f"a text is not in the saved vectors and the {self.name} embedder "
                    f"could not be loaded: {error}"
                ) from error
        return self._inner

    def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float] | None] = [None] * len(texts)
        missing: list[int] = []
        for i, text in enumerate(texts):
            blob = self.cache.get("vectors", _key(self.model, text)) if self.cache else None
            if blob is None:
                missing.append(i)
            else:
                out[i] = from_blob(blob).tolist()
        self.from_cache += len(texts) - len(missing)
        if missing:
            vectors = self._model().embed([texts[i] for i in missing])
            self.computed += len(missing)
            for i, vector in zip(missing, vectors, strict=True):
                out[i] = [float(x) for x in np.asarray(vector, dtype=np.float32)]
                if self.cache:
                    self.cache.put("vectors", _key(self.model, texts[i]), to_blob(vector))
        return out  # type: ignore[return-value]


class CachedReranker:
    """The same idea for a reranker: one saved score per (question, text) pair."""

    def __init__(self, provider: str, cache: Cache | None = None, inner: Reranker | None = None):
        self.name = provider
        self.model = catalog()["rerankers"].get(provider, {}).get("model", provider)
        self.cache = cache
        self._inner = inner
        self.from_cache = 0
        self.computed = 0

    def score(self, query: str, texts: list[str]) -> list[float]:
        out: list[float | None] = [None] * len(texts)
        missing: list[int] = []
        for i, text in enumerate(texts):
            saved = self.cache.get("scores", _key(self.model, query, text)) if self.cache else None
            if saved is None:
                missing.append(i)
            else:
                out[i] = float(saved)
        self.from_cache += len(texts) - len(missing)
        if missing:
            if self._inner is None:
                try:
                    self._inner = get_reranker(self.name)
                except Exception as error:
                    raise SearchError(
                        f"a (question, passage) pair is not in the saved scores and the "
                        f"{self.name} reranker could not be loaded: {error}"
                    ) from error
            scores = self._inner.score(query, [texts[i] for i in missing])
            self.computed += len(missing)
            for i, score in zip(missing, scores, strict=True):
                out[i] = float(score)
                if self.cache:
                    self.cache.put("scores", _key(self.model, query, texts[i]), float(score))
        return out  # type: ignore[return-value]


def cached_embedder(provider: str, *, use_saved: bool = True, fill: bool = False) -> Embedder:
    """The embedder for `provider`. For `local`, saved vectors are tried first."""
    if provider == "fake" or not (use_saved or fill):
        return CachedEmbedder(provider, None)
    return CachedEmbedder(provider, Cache(saved_cache(provider), write=fill))


def cached_reranker(provider: str, *, use_saved: bool = True, fill: bool = False) -> Reranker:
    if provider == "fake" or not (use_saved or fill):
        return CachedReranker(provider, None)
    return CachedReranker(provider, Cache(saved_cache(provider), write=fill))


# -- the index ------------------------------------------------------------------


@dataclass
class RagIndex:
    chunks: list[Chunk]
    matrix: np.ndarray  # one row per chunk
    provider: str
    model: str
    chunking: str  # the label of the Chunking that made the chunks, for example "titled-100"
    _by_id: dict[str, Chunk] = field(default_factory=dict, repr=False)

    def chunk(self, chunk_id: str) -> Chunk | None:
        if not self._by_id:
            self._by_id = {c.id: c for c in self.chunks}
        return self._by_id.get(chunk_id)


def build(articles: list[Article], chunking: Chunking, embedder: Embedder) -> RagIndex:
    """Split every article, embed every chunk, keep it all in memory."""
    chunks = chunking.split_all(articles)
    vectors = embedder.embed([c.indexed for c in chunks])
    return RagIndex(
        chunks=chunks,
        matrix=np.asarray(vectors, dtype=np.float32),
        provider=embedder.name,
        model=model_name(embedder.name),
        chunking=chunking.label,
    )


SCHEMA = """
CREATE TABLE meta   (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE docs   (doc TEXT PRIMARY KEY, hash TEXT NOT NULL);
CREATE TABLE chunks (id TEXT PRIMARY KEY, doc TEXT NOT NULL, position INTEGER NOT NULL,
                     text TEXT NOT NULL, title TEXT NOT NULL, section TEXT NOT NULL,
                     updated TEXT NOT NULL, vector BLOB NOT NULL);
"""


@dataclass
class SyncReport:
    """What one run of `sync` did."""

    rebuilt: bool = False  # the chunking or the model changed, so nothing could be kept
    new: list[str] = field(default_factory=list)  # articles that were not in the index
    changed: list[str] = field(default_factory=list)  # articles whose text changed
    removed: list[str] = field(default_factory=list)  # articles that are gone
    unchanged: int = 0
    chunks_embedded: int = 0
    chunks_kept: int = 0
    chunks_deleted: int = 0

    def text(self) -> str:
        lines = []
        if self.rebuilt:
            lines.append("the chunking or the embedding model changed: rebuilt from nothing")
        lines.append(
            f"articles  {len(self.new)} new, {len(self.changed)} changed, "
            f"{len(self.removed)} removed, {self.unchanged} unchanged"
        )
        for label, docs in (("changed", self.changed), ("removed", self.removed)):
            if docs:
                lines.append(f"{label:<9} {', '.join(docs)}")
        if self.new and len(self.new) <= 5:
            lines.append(f"{'new':<9} {', '.join(self.new)}")
        lines.append(
            f"chunks    {self.chunks_embedded} embedded, {self.chunks_kept} kept as they were, "
            f"{self.chunks_deleted} deleted"
        )
        return "\n".join(lines)


def sync(
    db_path: Path, articles: list[Article], chunking: Chunking, embedder: Embedder
) -> SyncReport:
    """Bring the index file in line with the articles, embedding only new and changed ones."""
    db_path = Path(db_path)
    report = SyncReport()
    wanted = {"provider": embedder.name, "model": model_name(embedder.name)}
    wanted["chunking"] = chunking.label
    if db_path.exists():
        db = sqlite3.connect(db_path)
        if dict(db.execute("SELECT key, value FROM meta")) != wanted:
            db.close()
            db_path.unlink()
            report.rebuilt = True
    if not db_path.exists():
        db = sqlite3.connect(db_path)
        db.executescript(SCHEMA)
        db.executemany("INSERT INTO meta VALUES (?, ?)", wanted.items())
    try:
        stored = dict(db.execute("SELECT doc, hash FROM docs"))
        current = {a.doc: a for a in articles}
        report.removed = sorted(set(stored) - set(current))
        todo: list[Article] = []
        for article in articles:
            if article.doc not in stored:
                report.new.append(article.doc)
                todo.append(article)
            elif stored[article.doc] != article.hash:
                report.changed.append(article.doc)
                todo.append(article)
            else:
                report.unchanged += 1
        for doc in report.removed + report.changed:
            gone = db.execute("DELETE FROM chunks WHERE doc = ?", (doc,)).rowcount
            report.chunks_deleted += gone
            db.execute("DELETE FROM docs WHERE doc = ?", (doc,))
        report.chunks_kept = db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        chunks = [chunk for article in todo for chunk in chunking.split(article)]
        vectors = embedder.embed([c.indexed for c in chunks]) if chunks else []
        report.chunks_embedded = len(chunks)
        position = {doc: i for i, doc in enumerate(current)}
        db.executemany(
            "INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (c.id, c.doc, position[c.doc], c.text, c.title, c.section, c.updated, to_blob(v))
                for c, v in zip(chunks, vectors, strict=True)
            ],
        )
        db.executemany("INSERT INTO docs VALUES (?, ?)", [(a.doc, a.hash) for a in todo])
        db.commit()
    finally:
        db.close()
    return report


def open_store(db_path: Path) -> RagIndex:
    db_path = Path(db_path)
    if not db_path.exists():
        raise SearchError(f"no index at {db_path}. Build one: python -m deskmate.rag index")
    db = sqlite3.connect(db_path)
    try:
        meta = dict(db.execute("SELECT key, value FROM meta"))
        rows = db.execute(
            "SELECT id, doc, text, title, section, updated, vector FROM chunks "
            "ORDER BY position, rowid"
        ).fetchall()
    finally:
        db.close()
    rows.sort(key=lambda r: (r[1], int(r[0].rpartition("#")[2])))
    return RagIndex(
        chunks=[Chunk(r[0], r[1], r[2], r[3], r[4], r[5]) for r in rows],
        matrix=np.vstack([from_blob(r[6]) for r in rows]),
        provider=meta["provider"],
        model=meta["model"],
        chunking=meta["chunking"],
    )
