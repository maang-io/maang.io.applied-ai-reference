"""DeskMate v2: answer from the retrieved passages, cite them, or decline.

    hits = retriever.search(question, k=5)
    reply = answer(llm, question, hits)        # reply.answer, reply.citations, reply.abstain

v0 put every article in the prompt. v2 puts in only the chunks the search returned, so the
prompt stays the same size however large the help centre grows. The model returns three
fields: the answer text, the ids of the passages it relied on, and whether it declined.

`stuffed` is v0's approach on the larger help centre, with the same prompt and the same
three fields, so the two can be compared on the same questions.
"""

from __future__ import annotations

from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field

from ..llm import Provider, user
from ..llm.types import Completion
from ..prompts import load_prompt
from .chunking import Chunk
from .corpus import Article
from .retrieve import Hit

ABSTAIN_TEXT = "I don't know. I'll connect you with a person."
DEFAULT_PROMPT = "rag/v1"


class GroundedAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    answer: str = Field(description="The reply to the customer.")
    citations: list[str] = Field(
        description="The ids of the passages the answer relies on, for example returns#3."
    )
    abstain: bool = Field(
        description="True when the reply declines to answer because the answer is not known."
    )


@dataclass
class Reply:
    """One answer, with what it was built from."""

    answer: str
    citations: list[str]
    abstain: bool
    retrieved: list[Chunk]
    completion: Completion | None  # None when no model was called

    def cited(self) -> list[Chunk]:
        """The cited passages that really were retrieved, in the order they were cited."""
        by_id = {c.id: c for c in self.retrieved}
        return [by_id[i] for i in dict.fromkeys(self.citations) if i in by_id]


def format_passage(chunk: Chunk) -> str:
    """One passage as the model sees it. The metadata line is included when the chunk has one."""
    body = f"{chunk.context}\n{chunk.text}" if chunk.context else chunk.text
    return f'<passage id="{chunk.id}">\n{body}\n</passage>'


def format_passages(chunks: list[Chunk]) -> str:
    return "\n\n".join(format_passage(c) for c in chunks)


def system_prompt(chunks: list[Chunk], prompt: str = DEFAULT_PROMPT) -> str:
    name, _, version = prompt.partition("/")
    return load_prompt(name, version or None).render(passages=format_passages(chunks))


def answer(
    llm: Provider,
    question: str,
    hits: list[Hit] | list[Chunk],
    *,
    prompt: str = DEFAULT_PROMPT,
    model: str | None = None,
    max_tokens: int = 4000,
) -> Reply:
    """Answer `question` from the retrieved passages.

    With nothing retrieved, no model is called: there is nothing to answer from. With the
    fake provider the "answer" is the first passage quoted back, which costs nothing and is
    enough to check the plumbing: the prompt, the citations and the graders.
    """
    chunks = [h.chunk if isinstance(h, Hit) else h for h in hits]
    if not chunks:
        return Reply(ABSTAIN_TEXT, [], True, [], None)
    system = system_prompt(chunks, prompt)
    if llm.name == "fake":
        completion = llm.complete([user(question)], system=system, model=model)
        quote = " ".join(chunks[0].text.split()[:60])
        return Reply(quote, [chunks[0].id], False, chunks, completion)
    parsed, completion = llm.structured(
        [user(question)], GroundedAnswer, system=system, model=model, max_tokens=max_tokens
    )
    citations = [c.strip().strip("[]") for c in parsed.citations]
    return Reply(parsed.answer, citations, parsed.abstain, chunks, completion)


def article_chunks(articles: list[Article]) -> list[Chunk]:
    """Every article as one passage whose id is the article's name."""
    return [
        Chunk(id=a.doc, doc=a.doc, text=a.text.strip(), title="", section="", updated="")
        for a in articles
    ]


def stuffed(
    llm: Provider,
    question: str,
    articles: list[Article],
    *,
    prompt: str = DEFAULT_PROMPT,
    model: str | None = None,
    max_tokens: int = 4000,
) -> Reply:
    """No retrieval: every article goes in the prompt, as DeskMate v0 did with six."""
    return answer(
        llm, question, article_chunks(articles), prompt=prompt, model=model, max_tokens=max_tokens
    )
