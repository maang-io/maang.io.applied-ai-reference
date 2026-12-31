"""The larger help centre: 67 short articles in data/helpdocs-v2.

The six articles of data/helpdocs are in it word for word. The rest were written for the
course (see data/helpdocs-v2/README.md). An article is a Markdown file: a `# Title` line,
usually a `Last updated: YYYY-MM-DD` line, then paragraphs, lists, tables and `## Sections`.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from ..llm import Provider, TokenCounter, user

HELPDOCS_V2 = Path(__file__).resolve().parents[3] / "data" / "helpdocs-v2"

_UPDATED = re.compile(r"^Last updated: (\d{4}-\d{2}-\d{2})\s*$", re.MULTILINE)


@dataclass(frozen=True)
class Article:
    doc: str  # the file name without ".md", for example "store-portland"
    title: str
    updated: str  # "2026-06-01", or "" when the article has no date line
    text: str  # the whole file

    @property
    def hash(self) -> str:
        """Changes when the article's text changes. The index compares it to find what to redo."""
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()[:16]

    @property
    def words(self) -> int:
        return len(self.text.split())


def parse_article(text: str, doc: str) -> Article:
    title = next((ln[2:].strip() for ln in text.splitlines() if ln.startswith("# ")), doc)
    updated = _UPDATED.search(text)
    return Article(doc=doc, title=title, updated=updated.group(1) if updated else "", text=text)


def load_corpus(directory: Path = HELPDOCS_V2) -> list[Article]:
    paths = sorted(p for p in Path(directory).glob("*.md") if p.name != "README.md")
    return [parse_article(p.read_text(encoding="utf-8"), p.stem) for p in paths]


def as_one_prompt(articles: list[Article]) -> str:
    """Every article in one block of text: what "put it all in the prompt" would send."""
    return "\n\n".join(f'<article name="{a.doc}">\n{a.text.strip()}\n</article>' for a in articles)


def count_corpus_tokens(llm: Provider, articles: list[Article]) -> int | None:
    """Tokens in the whole corpus, counted by the provider. None if it cannot count."""
    if not isinstance(llm, TokenCounter):
        return None
    try:
        return llm.count_tokens([user(as_one_prompt(articles))])
    except NotImplementedError:
        return None
