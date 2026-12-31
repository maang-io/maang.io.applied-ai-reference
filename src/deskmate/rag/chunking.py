"""Three ways to split an article into chunks.

    fixed     every `size` words, wherever that falls, with `overlap` words repeated
    sections  at headings and paragraphs, packed up to `size` words
    titled    the same pieces as `sections`, and each chunk keeps the article's title,
              its section and its date as metadata

A chunk has two texts. `text` is the piece of the article. `indexed` is what the search
sees: for `titled` it is the metadata line followed by the text, for the others it is the
text alone. Sizes are in words, so no tokenizer is needed; one word is a little over one token.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

from .corpus import Article

STRATEGIES = ("fixed", "sections", "titled")


@dataclass(frozen=True)
class Chunk:
    id: str  # the article and a number, for example "store-portland#3"
    doc: str
    text: str
    title: str = ""  # metadata: empty unless the strategy keeps it
    section: str = ""
    updated: str = ""

    @property
    def context(self) -> str:
        """The metadata as one line, for example "Kestrel store: Portland > Opening hours"."""
        if not self.title:
            return ""
        line = self.title + (f" > {self.section}" if self.section else "")
        return line + (f" (updated {self.updated})" if self.updated else "")

    @property
    def indexed(self) -> str:
        """What is embedded and what keyword search reads."""
        return f"{self.context}\n{self.text}" if self.context else self.text

    @property
    def words(self) -> int:
        return len(self.text.split())


@dataclass(frozen=True)
class Chunking:
    """One chunking configuration. `overlap` is used by `fixed` only."""

    strategy: str = "titled"
    size: int = 100
    overlap: int = 0

    def __post_init__(self) -> None:
        if self.strategy not in STRATEGIES:
            raise ValueError(f"unknown strategy {self.strategy!r}; choose one of {STRATEGIES}")
        if self.size < 1 or not 0 <= self.overlap < self.size:
            raise ValueError("size must be positive and overlap smaller than size")

    @property
    def label(self) -> str:
        return f"{self.strategy}-{self.size}" + (f"-o{self.overlap}" if self.overlap else "")

    def split(self, article: Article) -> list[Chunk]:
        return _SPLITTERS[self.strategy](article, self)

    def split_all(self, articles: list[Article]) -> list[Chunk]:
        return [chunk for article in articles for chunk in self.split(article)]


# -- 1. fixed size --------------------------------------------------------------


def fixed_chunks(article: Article, config: Chunking) -> list[Chunk]:
    """Cut every `size` words. Each chunk starts `size - overlap` words after the one before.

    The cut pays no attention to the text: it can fall in the middle of a sentence, a list
    or a table row. With an overlap, the words around a cut are in both chunks.
    """
    spans = [m.span() for m in re.finditer(r"\S+", article.text)]
    step = config.size - config.overlap
    chunks: list[Chunk] = []
    for start in range(0, len(spans), step):
        window = spans[start : start + config.size]
        text = article.text[window[0][0] : window[-1][1]]
        chunks.append(Chunk(id=f"{article.doc}#{len(chunks) + 1}", doc=article.doc, text=text))
        if start + config.size >= len(spans):
            break  # this window reached the end; another one would only repeat the overlap
    return chunks


# -- 2. by heading and paragraph ------------------------------------------------


@dataclass
class Block:
    """One paragraph, list or table, with the section it sits in."""

    kind: str  # paragraph | list | table
    section: str  # the "## Heading" it is under, or "" before the first one
    lines: list[str]

    @property
    def text(self) -> str:
        return "\n".join(self.lines)


_LIST_ITEM = re.compile(r"^(?:-|\d+\.)\s+")


def parse_blocks(markdown: str) -> list[Block]:
    """The article as blocks. The title line and the "Last updated" line are left out."""
    blocks: list[Block] = []
    section = ""
    current: Block | None = None
    for raw in markdown.splitlines():
        line = raw.rstrip()
        if not line.strip() or line.startswith("# ") or line.startswith("Last updated:"):
            current = None
            continue
        if line.startswith("## "):
            section, current = line[3:].strip(), None
            continue
        kind = (
            "table" if line.startswith("|") else "list" if _LIST_ITEM.match(line) else "paragraph"
        )
        if current is None or current.kind != kind or current.section != section:
            current = Block(kind, section, [])
            blocks.append(current)
        current.lines.append(line)
    return blocks


def _words(text: str) -> int:
    return len(text.split())


def split_block(block: Block, size: int) -> list[Block]:
    """A block that is longer than `size` words, cut where its structure allows.

    A list is cut between items. A table is cut between rows, and every piece gets the
    header row again, so no piece is a row of bare numbers. A paragraph is cut between
    sentences.
    """
    if _words(block.text) <= size:
        return [block]
    if block.kind == "table":
        head, rows = block.lines[:2], block.lines[2:]
    elif block.kind == "list":
        head, rows = [], block.lines
    else:
        head, rows = [], re.split(r"(?<=[.!?])\s+", " ".join(block.lines))
    pieces: list[Block] = []
    current: list[str] = []
    for row in rows:
        if current and _words("\n".join(head + current + [row])) > size:
            pieces.append(Block(block.kind, block.section, head + current))
            current = []
        current.append(row)
    pieces.append(Block(block.kind, block.section, head + current))
    if block.kind == "paragraph":
        pieces = [Block("paragraph", p.section, [" ".join(p.lines)]) for p in pieces]
    return pieces


def _groups(article: Article, size: int) -> list[list[Block]]:
    """Blocks packed into groups of up to `size` words, in order, never across articles."""
    pieces = [p for block in parse_blocks(article.text) for p in split_block(block, size)]
    groups: list[list[Block]] = []
    for piece in pieces:
        if groups and sum(_words(b.text) for b in groups[-1]) + _words(piece.text) <= size:
            groups[-1].append(piece)
        else:
            groups.append([piece])
    return groups


def _sections(group: list[Block]) -> list[str]:
    seen: list[str] = []
    for block in group:
        if block.section and block.section not in seen:
            seen.append(block.section)
    return seen


def section_chunks(article: Article, config: Chunking) -> list[Chunk]:
    """Cut at headings and paragraphs. A heading stays in the text, above its first block.

    The chunk is still plain text: nothing says which article it came from, unless the
    words of the piece happen to.
    """
    chunks: list[Chunk] = []
    shown: set[str] = set()
    for group in _groups(article, config.size):
        parts: list[str] = []
        for block in group:
            if block.section and block.section not in shown:
                shown.add(block.section)
                parts.append(f"## {block.section}")
            parts.append(block.text)
        chunks.append(
            Chunk(id=f"{article.doc}#{len(chunks) + 1}", doc=article.doc, text="\n\n".join(parts))
        )
    return chunks


# -- 3. by heading, with the title and section kept as metadata ------------------


def titled_chunks(article: Article, config: Chunking) -> list[Chunk]:
    """The same pieces as `section_chunks`, and each one knows where it came from."""
    chunks: list[Chunk] = []
    for group in _groups(article, config.size):
        chunks.append(
            Chunk(
                id=f"{article.doc}#{len(chunks) + 1}",
                doc=article.doc,
                text="\n\n".join(block.text for block in group),
                title=article.title,
                section=" / ".join(_sections(group)),
                updated=article.updated,
            )
        )
    return chunks


_SPLITTERS: dict[str, Callable[[Article, Chunking], list[Chunk]]] = {
    "fixed": fixed_chunks,
    "sections": section_chunks,
    "titled": titled_chunks,
}
