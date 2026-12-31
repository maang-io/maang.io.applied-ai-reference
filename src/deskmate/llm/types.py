"""Provider-neutral types. Every adapter converts to and from these."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

Role = Literal["user", "assistant", "tool"]


@dataclass
class ToolSpec:
    """A tool the model may ask your code to run. `parameters` is a JSON Schema object."""

    name: str
    description: str
    parameters: dict[str, Any]


@dataclass
class ToolCall:
    """The model's request to run a tool. Your code runs it; the model never does."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class Message:
    """One turn of a conversation.

    - role "user": `content` is what the user said.
    - role "assistant": `content` is the model's text; `tool_calls` are its tool requests.
    - role "tool": `content` is the result of the tool call named by `tool_call_id`.

    `raw` holds the provider's own form of an assistant turn. Adapters send it back
    unchanged when it came from the same provider, because some providers attach
    blocks (for example reasoning) that must be replayed exactly.
    """

    role: Role
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None
    is_error: bool = False
    raw: Any = None
    raw_provider: str | None = None


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0


@dataclass
class Completion:
    """The result of one model call."""

    text: str
    model: str
    provider: str
    usage: Usage = field(default_factory=Usage)
    tool_calls: list[ToolCall] = field(default_factory=list)
    stop_reason: str = "end"  # end | max_tokens | tool_calls | refusal | other
    latency_s: float = 0.0
    raw: Any = None

    def as_message(self) -> Message:
        """This completion as an assistant turn, ready to append to the conversation."""
        return Message(
            role="assistant",
            content=self.text,
            tool_calls=list(self.tool_calls),
            raw=self.raw,
            raw_provider=self.provider,
        )


def user(text: str) -> Message:
    return Message(role="user", content=text)


def tool_result(call: ToolCall, content: str, *, is_error: bool = False) -> Message:
    return Message(role="tool", content=content, tool_call_id=call.id, is_error=is_error)
