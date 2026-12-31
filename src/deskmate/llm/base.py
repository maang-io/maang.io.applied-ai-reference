"""The adapter interface. A provider is anything that implements these three methods.

`TokenCounter` is an optional capability: an adapter has it when its API can count the
tokens of a request without running the model.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Protocol, TypeVar, runtime_checkable

from pydantic import BaseModel

from .types import Completion, Message, ToolSpec

T = TypeVar("T", bound=BaseModel)


class TextStream:
    """Iterate to get text as it arrives. After the loop, `completion` holds the final result."""

    def __init__(self, chunks: Iterator[str], finish: Callable[[], Completion]):
        self._chunks = chunks
        self._finish = finish
        self.completion: Completion | None = None

    def __iter__(self) -> Iterator[str]:
        yield from self._chunks
        self.completion = self._finish()


@runtime_checkable
class Provider(Protocol):
    name: str

    def complete(
        self,
        messages: list[Message],
        *,
        system: str | None = None,
        model: str | None = None,
        max_tokens: int = 16000,
        tools: list[ToolSpec] | None = None,
    ) -> Completion:
        """One call. With `tools`, the result may carry `tool_calls` for your code to run."""
        ...

    def stream(
        self,
        messages: list[Message],
        *,
        system: str | None = None,
        model: str | None = None,
        max_tokens: int = 64000,
    ) -> TextStream:
        """One call, with the text delivered as it is produced."""
        ...

    def structured(
        self,
        messages: list[Message],
        schema: type[T],
        *,
        system: str | None = None,
        model: str | None = None,
        max_tokens: int = 16000,
    ) -> tuple[T, Completion]:
        """One call whose answer is validated against a Pydantic model."""
        ...


@runtime_checkable
class TokenCounter(Protocol):
    """Optional. Check with `isinstance(provider, TokenCounter)` before you rely on it."""

    def count_tokens(
        self,
        messages: list[Message],
        *,
        system: str | None = None,
        model: str | None = None,
    ) -> int:
        """Input tokens this request would use, counted without running the model."""
        ...
