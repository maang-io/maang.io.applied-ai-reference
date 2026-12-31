"""OpenAI adapter, built on the official `openai` SDK (Chat Completions API).

Chat Completions is used because many other providers and local servers speak the
same protocol: set OPENAI_BASE_URL and OPENAI_API_KEY to point this adapter at one.
"""

from __future__ import annotations

import json
import time
from typing import Any

import openai

from ..models import resolve_model
from .base import T, TextStream
from .types import Completion, Message, ToolCall, ToolSpec, Usage

_STOP = {
    "stop": "end",
    "length": "max_tokens",
    "tool_calls": "tool_calls",
    "content_filter": "refusal",
}


class OpenAIProvider:
    name = "openai"

    def __init__(self, client: openai.OpenAI | None = None):
        # The zero-argument client reads OPENAI_API_KEY and, if set, OPENAI_BASE_URL.
        self.client = client or openai.OpenAI()

    # -- conversion ---------------------------------------------------------

    def _messages(self, messages: list[Message], system: str | None) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        if system:
            out.append({"role": "system", "content": system})
        for m in messages:
            if m.role == "user":
                out.append({"role": "user", "content": m.content})
            elif m.role == "tool":
                out.append({"role": "tool", "tool_call_id": m.tool_call_id, "content": m.content})
            else:
                item: dict[str, Any] = {"role": "assistant", "content": m.content or None}
                if m.tool_calls:
                    item["tool_calls"] = [
                        {
                            "id": c.id,
                            "type": "function",
                            "function": {"name": c.name, "arguments": json.dumps(c.arguments)},
                        }
                        for c in m.tool_calls
                    ]
                out.append(item)
        return out

    @staticmethod
    def _tools(tools: list[ToolSpec]) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                },
            }
            for t in tools
        ]

    @staticmethod
    def _usage(u: Any) -> Usage:
        if u is None:
            return Usage()
        details = getattr(u, "prompt_tokens_details", None)
        cached = (getattr(details, "cached_tokens", None) or 0) if details else 0
        return Usage(
            input_tokens=u.prompt_tokens or 0,
            output_tokens=u.completion_tokens or 0,
            cached_input_tokens=cached,
        )

    def _completion(self, response: Any, started: float) -> Completion:
        choice = response.choices[0]
        msg = choice.message
        calls = [
            ToolCall(id=c.id, name=c.function.name, arguments=json.loads(c.function.arguments))
            for c in (msg.tool_calls or [])
        ]
        refused = bool(getattr(msg, "refusal", None))
        return Completion(
            text=msg.content or "",
            model=response.model,
            provider=self.name,
            usage=self._usage(response.usage),
            tool_calls=calls,
            stop_reason="refusal" if refused else _STOP.get(choice.finish_reason or "", "other"),
            latency_s=time.perf_counter() - started,
        )

    # -- the interface ------------------------------------------------------

    def complete(
        self,
        messages: list[Message],
        *,
        system: str | None = None,
        model: str | None = None,
        max_tokens: int = 16000,
        tools: list[ToolSpec] | None = None,
    ) -> Completion:
        kwargs: dict[str, Any] = {
            "model": resolve_model(self.name, model),
            "messages": self._messages(messages, system),
            "max_completion_tokens": max_tokens,
        }
        if tools:
            kwargs["tools"] = self._tools(tools)
        started = time.perf_counter()
        response = self.client.chat.completions.create(**kwargs)
        return self._completion(response, started)

    def count_tokens(
        self,
        messages: list[Message],
        *,
        system: str | None = None,
        model: str | None = None,
    ) -> int:
        raise NotImplementedError(
            "The OpenAI adapter cannot count tokens before sending: the Chat Completions API "
            "it uses has no token counting endpoint. Count locally with a tokenizer library "
            "that matches your model, or read `usage` from the response after the call."
        )

    def stream(
        self,
        messages: list[Message],
        *,
        system: str | None = None,
        model: str | None = None,
        max_tokens: int = 64000,
    ) -> TextStream:
        name = resolve_model(self.name, model)
        started = time.perf_counter()
        events = self.client.chat.completions.create(
            model=name,
            messages=self._messages(messages, system),
            max_completion_tokens=max_tokens,
            stream=True,
            stream_options={"include_usage": True},
        )
        state: dict[str, Any] = {"text": [], "usage": None, "finish": None, "model": name}

        def chunks():
            for event in events:
                if getattr(event, "usage", None):
                    state["usage"] = event.usage  # arrives in the last event
                if getattr(event, "model", None):
                    state["model"] = event.model
                if not event.choices:
                    continue
                choice = event.choices[0]
                if choice.finish_reason:
                    state["finish"] = choice.finish_reason
                piece = choice.delta.content
                if piece:
                    state["text"].append(piece)
                    yield piece

        def finish() -> Completion:
            return Completion(
                text="".join(state["text"]),
                model=state["model"],
                provider=self.name,
                usage=self._usage(state["usage"]),
                stop_reason=_STOP.get(state["finish"] or "", "other"),
                latency_s=time.perf_counter() - started,
            )

        return TextStream(chunks(), finish)

    def structured(
        self,
        messages: list[Message],
        schema: type[T],
        *,
        system: str | None = None,
        model: str | None = None,
        max_tokens: int = 16000,
    ) -> tuple[T, Completion]:
        started = time.perf_counter()
        response = self.client.chat.completions.parse(
            model=resolve_model(self.name, model),
            messages=self._messages(messages, system),
            max_completion_tokens=max_tokens,
            response_format=schema,
        )
        completion = self._completion(response, started)
        parsed = response.choices[0].message.parsed
        if parsed is None:
            raise ValueError(
                f"no structured answer (stop_reason={completion.stop_reason}); "
                "the output may be cut off or declined"
            )
        return parsed, completion
