"""Search the help centre by meaning: split it into passages, embed them, store, rank.

    uv run python -m deskmate.search passages                 # the passages, with their ids
    uv run python -m deskmate.search build                    # embed them into a SQLite file
    uv run python -m deskmate.search ask "Can I get my money back?"
    uv run python -m deskmate.search compare                  # ten test questions, each method

`build` uses the embedder named in EMBED_PROVIDER (openai, local or fake) and writes
`helpdocs-<provider>.sqlite`. The other commands read that file, or the one given with --db.

An index remembers which model made its vectors, because a question must be embedded by
the same model as the passages. Vectors from two different models cannot be compared.

No model on this machine? `data/search/helpdocs-local.sqlite` holds the passage vectors and
the ten test question vectors from the local model, so the ranking step runs anywhere:

    uv run python -m deskmate.search compare --db data/search/helpdocs-local.sqlite
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sqlite3
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .assistant import HELPDOCS
from .llm.embeddings import Embedder, get_embedder
from .models import catalog

QUESTIONS = HELPDOCS.parent / "search" / "questions.jsonl"
SAVED_INDEX = HELPDOCS.parent / "search" / "helpdocs-local.sqlite"


class SearchError(Exception):
    """Something the person running the search can fix: a missing file, a wrong model."""


# -- 1. split the articles into passages ---------------------------------------


@dataclass(frozen=True)
class Passage:
    id: str  # the article's file name and a number, for example "returns#5"
    doc: str
    text: str


_LIST_ITEM = re.compile(r"^(?:-|\d+\.)\s+")


def split_passages(markdown: str, doc: str) -> list[Passage]:
    """One passage per paragraph and one per list item. The title line is left out.

    A whole article is too coarse to point at: the answer is usually one sentence of it.
    Each bullet in these articles is one fact, so each bullet becomes one passage.
    """
    texts: list[str] = []
    for block in re.split(r"\n\s*\n", markdown):
        paragraph: list[str] = []
        for line in block.strip().splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if _LIST_ITEM.match(line):
                texts.append(_LIST_ITEM.sub("", line))
            else:
                paragraph.append(line)
        if paragraph:
            texts.append(" ".join(paragraph))
    return [
        Passage(id=f"{doc}#{number}", doc=doc, text=text.replace("**", ""))
        for number, text in enumerate(texts, start=1)
    ]


def load_passages(directory: Path = HELPDOCS) -> list[Passage]:
    passages: list[Passage] = []
    for path in sorted(directory.glob("*.md")):
        passages.extend(split_passages(path.read_text(encoding="utf-8"), path.stem))
    return passages


# -- 2. embed the passages and store the vectors in SQLite ----------------------

SCHEMA = """
CREATE TABLE meta      (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE passages  (id TEXT PRIMARY KEY, doc TEXT NOT NULL, text TEXT NOT NULL,
                        vector BLOB NOT NULL);
CREATE TABLE questions (text TEXT PRIMARY KEY, vector BLOB NOT NULL);
"""


def to_blob(vector: list[float]) -> bytes:
    """A vector as bytes: 4 bytes per number (32-bit floats)."""
    return np.asarray(vector, dtype=np.float32).tobytes()


def from_blob(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32)


def model_name(provider: str) -> str:
    return catalog()["embeddings"].get(provider, {}).get("model", provider)


def build_index(
    db_path: Path,
    embedder: Embedder,
    passages: list[Passage] | None = None,
    questions: list[str] | None = None,
) -> int:
    """Embed every passage (and any questions to keep), and write them to a new SQLite file."""
    passages = load_passages() if passages is None else passages
    questions = questions or []
    vectors = embedder.embed([p.text for p in passages])
    question_vectors = embedder.embed(questions) if questions else []

    db_path = Path(db_path)
    db_path.unlink(missing_ok=True)
    with sqlite3.connect(db_path) as db:
        db.executescript(SCHEMA)
        meta = {
            "provider": embedder.name,
            "model": model_name(embedder.name),
            "dimensions": str(len(vectors[0])),
        }
        db.executemany("INSERT INTO meta VALUES (?, ?)", meta.items())
        db.executemany(
            "INSERT INTO passages VALUES (?, ?, ?, ?)",
            [(p.id, p.doc, p.text, to_blob(v)) for p, v in zip(passages, vectors, strict=True)],
        )
        db.executemany(
            "INSERT INTO questions VALUES (?, ?)",
            [(q, to_blob(v)) for q, v in zip(questions, question_vectors, strict=True)],
        )
    db.close()
    return len(passages)


@dataclass
class Index:
    """Everything read back from the SQLite file, with the vectors as one NumPy matrix."""

    path: Path
    provider: str
    model: str
    passages: list[Passage]
    matrix: np.ndarray  # one row per passage
    questions: dict[str, np.ndarray]  # question vectors that were stored at build time

    @property
    def dimensions(self) -> int:
        return int(self.matrix.shape[1])


def open_index(db_path: Path) -> Index:
    db_path = Path(db_path)
    if not db_path.exists():
        raise SearchError(f"no index at {db_path}. Build one: python -m deskmate.search build")
    db = sqlite3.connect(db_path)
    try:
        meta = dict(db.execute("SELECT key, value FROM meta"))
        rows = db.execute("SELECT id, doc, text, vector FROM passages ORDER BY rowid").fetchall()
        questions = {text: from_blob(blob) for text, blob in db.execute("SELECT * FROM questions")}
    finally:
        db.close()
    return Index(
        path=db_path,
        provider=meta["provider"],
        model=meta["model"],
        passages=[Passage(id=r[0], doc=r[1], text=r[2]) for r in rows],
        matrix=np.vstack([from_blob(r[3]) for r in rows]),
        questions=questions,
    )


# -- 3. rank by cosine similarity ----------------------------------------------


def cosine_scores(matrix: np.ndarray, vector: np.ndarray) -> np.ndarray:
    """Cosine similarity of one vector with every row of the matrix.

    Cosine is the dot product divided by both lengths. It is 1 when two vectors point
    the same way and 0 when they have nothing in common, whatever their lengths.
    """
    lengths = np.linalg.norm(matrix, axis=1) * np.linalg.norm(vector)
    return (matrix @ vector) / np.where(lengths == 0, 1.0, lengths)


def question_vector(index: Index, question: str, embedder: Embedder | None = None) -> np.ndarray:
    """The stored vector if this question was kept at build time; otherwise embed it now."""
    if question in index.questions:
        return index.questions[question]
    embedder = embedder or get_embedder(index.provider)
    if embedder.name != index.provider or model_name(embedder.name) != index.model:
        raise SearchError(
            f"{index.path} was built with {index.provider} ({index.model}); "
            f"the question must be embedded by the same model, not {embedder.name}"
        )
    return np.asarray(embedder.embed([question])[0], dtype=np.float32)


Ranked = list[tuple[Passage, float]]  # best first


def embedding_rank(index: Index, question: str, embedder: Embedder | None = None) -> Ranked:
    scores = cosine_scores(index.matrix, question_vector(index, question, embedder))
    order = np.argsort(-scores, kind="stable")
    return [(index.passages[i], float(scores[i])) for i in order]


# -- 4. the baseline: keyword search --------------------------------------------


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def keyword_rank(
    passages: list[Passage], question: str, k1: float = 1.5, b: float = 0.75
) -> Ranked:
    """BM25, the usual keyword ranking. Passages that share no word with the question are left out.

    A passage scores higher when it contains the question's words, more so when the word
    is rare across passages (idf) and when the passage is short. It matches exact words
    only: "refund" does not match "refunds", and never matches "money back".
    """
    docs = [Counter(words(p.text)) for p in passages]
    average_length = sum(sum(d.values()) for d in docs) / len(docs)
    containing = Counter(word for d in docs for word in d)  # passages that contain each word

    ranked = []
    for passage, doc in zip(passages, docs, strict=True):
        length = sum(doc.values())
        score = 0.0
        for word in set(words(question)):
            if word not in doc:
                continue
            idf = math.log(1 + (len(docs) - containing[word] + 0.5) / (containing[word] + 0.5))
            tf = doc[word]
            score += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * length / average_length))
        if score > 0:
            ranked.append((passage, score))
    return sorted(ranked, key=lambda pair: -pair[1])


# -- 5. measure: ten questions, each with the passage that answers it -----------


@dataclass(frozen=True)
class Question:
    id: str
    kind: str  # "shared": uses the article's words. "paraphrase": says it in other words.
    text: str
    passage: str  # the id of the passage that answers it


def load_questions(path: Path = QUESTIONS) -> list[Question]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    return [Question(r["id"], r["kind"], r["question"], r["passage"]) for r in rows]


def rank_of(ranked: Ranked, passage_id: str) -> int | None:
    """Where the right passage came: 1 is first. None: it was not returned at all."""
    for position, (passage, _) in enumerate(ranked, start=1):
        if passage.id == passage_id:
            return position
    return None


@dataclass
class Comparison:
    """For each method (a column), the rank of the right passage for each question."""

    questions: list[Question]
    ranks: dict[str, list[int | None]]
    first: dict[str, list[Passage | None]]  # what each method put first

    def hits(self, method: str, top: int, kind: str | None = None) -> tuple[int, int]:
        chosen = [
            rank
            for question, rank in zip(self.questions, self.ranks[method], strict=True)
            if kind is None or question.kind == kind
        ]
        return sum(1 for rank in chosen if rank is not None and rank <= top), len(chosen)

    def table(self) -> str:
        methods = list(self.ranks)
        width = max(9, *(len(m) for m in methods)) + 2
        lines = [
            "rank of the right passage (1 is best, - means not found)",
            "",
            f"{'id':<5}{'kind':<12}{'right passage':<22}"
            + "".join(f"{m:<{width}}" for m in methods),
        ]
        for row, question in enumerate(self.questions):
            cells = "".join(f"{self.ranks[m][row] or '-':<{width}}" for m in methods)
            lines.append(f"{question.id:<5}{question.kind:<12}{question.passage:<22}{cells}")
        lines.append("")
        for label, top, kind in [
            ("in the top 1", 1, None),
            ("in the top 3", 3, None),
            ("top 1, shared words", 1, "shared"),
            ("top 1, paraphrase", 1, "paraphrase"),
            ("top 3, shared words", 3, "shared"),
            ("top 3, paraphrase", 3, "paraphrase"),
        ]:
            cells = "".join(f"{'{}/{}'.format(*self.hits(m, top, kind)):<{width}}" for m in methods)
            lines.append(f"{label:<39}{cells}")
        return "\n".join(line.rstrip() for line in lines)

    def misses(self) -> str:
        """Each case where the right passage was not first, with what came first instead."""
        lines = []
        for method in self.ranks:
            for row, question in enumerate(self.questions):
                rank = self.ranks[method][row]
                if rank == 1:
                    continue
                top = self.first[method][row]
                got = f'{top.id}: "{shorten(top.text, 60)}"' if top else "nothing"
                where = f"at rank {rank}" if rank else "not found"
                lines.append(f'{method:<9}{question.id}  "{question.text}"')
                lines.append(f"{'':<9}right passage {question.passage} {where}; first was {got}")
        return "\n".join(lines)


def compare(indexes: list[Index], questions: list[Question] | None = None) -> Comparison:
    """Keyword search, then each index, over the same questions."""
    questions = load_questions() if questions is None else questions
    methods = {"keyword": lambda q: keyword_rank(indexes[0].passages, q)}
    for index in indexes:
        methods[index.provider] = lambda q, index=index: embedding_rank(index, q)

    result = Comparison(questions, {m: [] for m in methods}, {m: [] for m in methods})
    for question in questions:
        for method, rank in methods.items():
            ranked = rank(question.text)
            result.ranks[method].append(rank_of(ranked, question.passage))
            result.first[method].append(ranked[0][0] if ranked else None)
    return result


# -- the command line -----------------------------------------------------------


def shorten(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."


def describe(index: Index) -> str:
    return (
        f"{index.path}  ({index.provider}: {index.model}, {len(index.passages)} passages, "
        f"{index.dimensions} numbers each)"
    )


def print_ranked(title: str, ranked: Ranked, top: int) -> None:
    print(title)
    if not ranked:
        print("  no passage shares a word with the question")
    for position, (passage, score) in enumerate(ranked[:top], start=1):
        print(f"  {position}  {score:6.3f}  {passage.id:<22}{shorten(passage.text, 70)}")
    print()


def default_db() -> Path:
    return Path(f"helpdocs-{os.environ.get('EMBED_PROVIDER', 'openai')}.sqlite")


def main() -> None:
    parser = argparse.ArgumentParser(description="Search the help centre by meaning.")
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("passages", help="list the passages the articles are split into")

    build = commands.add_parser("build", help="embed the passages and store them in SQLite")
    build.add_argument("--db", type=Path, help="the file to write (default: helpdocs-<provider>)")

    ask = commands.add_parser("ask", help="rank the passages for one question")
    ask.add_argument("question")
    ask.add_argument("--db", type=Path)
    ask.add_argument("--top", type=int, default=3)

    comparison = commands.add_parser("compare", help="ten test questions, each search method")
    comparison.add_argument("--db", type=Path, action="append", help="may be given more than once")

    args = parser.parse_args()
    try:
        if args.command == "passages":
            passages = load_passages()
            for passage in passages:
                print(f"{passage.id:<22}{shorten(passage.text, 90)}")
            print(f"\n{len(passages)} passages from {len({p.doc for p in passages})} articles")

        elif args.command == "build":
            path = args.db or default_db()
            embedder = get_embedder()
            count = build_index(path, embedder, questions=[q.text for q in load_questions()])
            index = open_index(path)
            print(f"embedded {count} passages with {index.provider} ({index.model})")
            size = index.dimensions
            print(f"each vector has {size} numbers, stored as {size * 4} bytes")
            print(f"also stored the vectors of {len(index.questions)} test questions")
            print(f"wrote {path} ({path.stat().st_size:,} bytes)")

        elif args.command == "ask":
            index = open_index(args.db or default_db())
            print(f"question  {args.question}")
            print(f"index     {describe(index)}")
            print()
            print_ranked(
                f"by embedding ({index.provider}), cosine similarity",
                embedding_rank(index, args.question),
                args.top,
            )
            print_ranked(
                "by keyword (BM25 score)", keyword_rank(index.passages, args.question), args.top
            )

        elif args.command == "compare":
            indexes = [open_index(path) for path in (args.db or [default_db()])]
            for index in indexes:
                print(f"index  {describe(index)}")
            print()
            result = compare(indexes)
            print(result.table())
            print()
            print("where the right passage was not first:")
            print(result.misses() or "  nowhere")
    except (SearchError, RuntimeError) as error:
        sys.exit(f"error: {error}")


if __name__ == "__main__":
    main()
