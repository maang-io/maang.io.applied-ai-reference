"""DeskMate v0: answer a support question from the help centre articles.

This version puts every article in the prompt. That only works because the help
centre is tiny; the retrieval lab replaces it.
"""

from __future__ import annotations

from pathlib import Path

from .llm import Provider, user
from .llm.types import Completion

HELPDOCS = Path(__file__).resolve().parents[2] / "data" / "helpdocs"

SYSTEM_TEMPLATE = """You are DeskMate, the support assistant for Kestrel Bikes, an online bike shop.

Answer the customer's question using only the help centre articles below.
- If the articles do not contain the answer, say you don't know and offer to connect \
the customer with a person. Do not guess.
- If the customer describes a safety problem (brakes, frame, battery fault), tell them \
to stop riding and say you are escalating to a person.
- Keep the answer under 80 words. Plain text, no headings.

<articles>
{articles}
</articles>"""


def load_articles(directory: Path = HELPDOCS) -> str:
    parts = []
    for path in sorted(directory.glob("*.md")):
        parts.append(
            f'<article name="{path.stem}">\n{path.read_text(encoding="utf-8").strip()}\n</article>'
        )
    return "\n\n".join(parts)


def system_prompt() -> str:
    return SYSTEM_TEMPLATE.format(articles=load_articles())


def answer(llm: Provider, question: str, *, model: str | None = None) -> Completion:
    return llm.complete([user(question)], system=system_prompt(), model=model, max_tokens=2000)
