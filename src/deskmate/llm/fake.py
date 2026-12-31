"""A provider that calls nothing. Tests and CI use it; so can you, to see the flow for free."""

from __future__ import annotations

from collections import deque
from typing import Any

from .base import T, TextStream
from .types import Completion, Message, ToolSpec, Usage


def _count(text: str) -> int:
    """A rough stand-in for a tokenizer: about four characters per token."""
    return max(1, len(text) // 4)


class FakeProvider:
    """Answers from a script, or echoes the last user message when the script is empty.

    script items: a string (the answer text), a Completion (returned as given),
    or a dict (the data for the next `structured` call).
    """

    name = "fake"

    def __init__(self, script: list[Any] | None = None):
        self.script: deque[Any] = deque(script or [])
        self.calls: list[dict[str, Any]] = []

    def _next(self, messages: list[Message], system: str | None) -> Completion:
        prompt = (system or "") + "".join(m.content for m in messages)
        item = self.script.popleft() if self.script else None
        if isinstance(item, Completion):
            return item
        if item is None:
            last_user = next((m.content for m in reversed(messages) if m.role == "user"), "")
            item = f"echo: {last_user}"
        text = item if isinstance(item, str) else str(item)
        return Completion(
            text=text,
            model="fake-1",
            provider=self.name,
            usage=Usage(input_tokens=_count(prompt), output_tokens=_count(text)),
        )

    def complete(
        self,
        messages: list[Message],
        *,
        system: str | None = None,
        model: str | None = None,
        max_tokens: int = 16000,
        tools: list[ToolSpec] | None = None,
    ) -> Completion:
        self.calls.append({"op": "complete", "messages": messages, "system": system})
        return self._next(messages, system)

    def count_tokens(
        self,
        messages: list[Message],
        *,
        system: str | None = None,
        model: str | None = None,
    ) -> int:
        """A rough estimate (about four characters per token), not a real tokenizer."""
        return _count((system or "") + "".join(m.content for m in messages))

    def stream(
        self,
        messages: list[Message],
        *,
        system: str | None = None,
        model: str | None = None,
        max_tokens: int = 64000,
    ) -> TextStream:
        self.calls.append({"op": "stream", "messages": messages, "system": system})
        completion = self._next(messages, system)
        words = completion.text.split(" ")
        pieces = [w if i == 0 else " " + w for i, w in enumerate(words)]
        return TextStream(iter(pieces), lambda: completion)

    def structured(
        self,
        messages: list[Message],
        schema: type[T],
        *,
        system: str | None = None,
        model: str | None = None,
        max_tokens: int = 16000,
    ) -> tuple[T, Completion]:
        self.calls.append({"op": "structured", "messages": messages, "system": system})
        if not self.script or not isinstance(self.script[0], dict):
            raise ValueError("FakeProvider.structured needs a dict as the next script item")
        data = self.script.popleft()
        parsed = schema.model_validate(data)
        text = parsed.model_dump_json()
        prompt = (system or "") + "".join(m.content for m in messages)
        return parsed, Completion(
            text=text,
            model="fake-1",
            provider=self.name,
            usage=Usage(input_tokens=_count(prompt), output_tokens=_count(text)),
        )
