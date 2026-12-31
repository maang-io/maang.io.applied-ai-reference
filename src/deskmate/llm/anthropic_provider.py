"""Claude adapter, built on the official `anthropic` SDK (Messages API)."""

from __future__ import annotations

import time
from typing import Any

import anthropic

from ..models import model_info, resolve_model
from .base import T, TextStream
from .types import Completion, Message, ToolCall, ToolSpec, Usage

_STOP = {
    "end_turn": "end",
    "stop_sequence": "end",
    "max_tokens": "max_tokens",
    "tool_use": "tool_calls",
    "refusal": "refusal",
}
_FALLBACK_BETA = "server-side-fallback-2026-07-01"


class AnthropicProvider:
    name = "anthropic"

    def __init__(self, client: anthropic.Anthropic | None = None):
        # The zero-argument client reads ANTHROPIC_API_KEY (or a signed-in profile).
        self.client = client or anthropic.Anthropic()

    # -- conversion ---------------------------------------------------------

    def _messages(self, messages: list[Message]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        pending_results: list[dict[str, Any]] = []

        def flush() -> None:
            # All results for one assistant turn go back in a single user message.
            if pending_results:
                out.append({"role": "user", "content": list(pending_results)})
                pending_results.clear()

        for m in messages:
            if m.role == "tool":
                block: dict[str, Any] = {
                    "type": "tool_result",
                    "tool_use_id": m.tool_call_id,
                    "content": m.content,
                }
                if m.is_error:
                    block["is_error"] = True
                pending_results.append(block)
                continue
            flush()
            if m.role == "user":
                out.append({"role": "user", "content": m.content})
            elif m.raw is not None and m.raw_provider == self.name:
                # Replay the provider's own blocks unchanged (thinking blocks must not be edited).
                out.append({"role": "assistant", "content": m.raw})
            else:
                blocks: list[dict[str, Any]] = []
                if m.content:
                    blocks.append({"type": "text", "text": m.content})
                for c in m.tool_calls:
                    blocks.append(
                        {"type": "tool_use", "id": c.id, "name": c.name, "input": c.arguments}
                    )
                out.append({"role": "assistant", "content": blocks})
        flush()
        return out

    @staticmethod
    def _tools(tools: list[ToolSpec]) -> list[dict[str, Any]]:
        return [
            {"name": t.name, "description": t.description, "input_schema": t.parameters}
            for t in tools
        ]

    def _completion(self, response: Any, started: float) -> Completion:
        text = "".join(b.text for b in response.content if b.type == "text")
        calls = [
            ToolCall(id=b.id, name=b.name, arguments=dict(b.input))
            for b in response.content
            if b.type == "tool_use"
        ]
        u = response.usage
        cached = getattr(u, "cache_read_input_tokens", None) or 0
        written = getattr(u, "cache_creation_input_tokens", None) or 0
        return Completion(
            text=text,
            model=response.model,
            provider=self.name,
            # Claude reports uncached input separately; we store the total.
            usage=Usage(
                input_tokens=u.input_tokens + cached + written,
                output_tokens=u.output_tokens,
                cached_input_tokens=cached,
            ),
            tool_calls=calls,
            stop_reason=_STOP.get(response.stop_reason or "", "other"),
            latency_s=time.perf_counter() - started,
            raw=response.content,
        )

    def _request(
        self,
        messages: list[Message],
        system: str | None,
        model: str | None,
        max_tokens: int,
    ) -> tuple[Any, dict[str, Any]]:
        """Returns the messages endpoint to call and the request arguments."""
        name = resolve_model(self.name, model)
        kwargs: dict[str, Any] = {
            "model": name,
            "max_tokens": max_tokens,
            "messages": self._messages(messages),
        }
        if system:
            kwargs["system"] = system
        endpoint = self.client.messages
        if model_info(self.name, name).get("server_fallback"):
            # On these models a safety classifier can decline a request. With this
            # option the API re-runs a declined request on a fallback model itself.
            endpoint = self.client.beta.messages
            kwargs["betas"] = [_FALLBACK_BETA]
            kwargs["fallbacks"] = "default"
        return endpoint, kwargs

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
        endpoint, kwargs = self._request(messages, system, model, max_tokens)
        if tools:
            kwargs["tools"] = self._tools(tools)
        started = time.perf_counter()
        response = endpoint.create(**kwargs)
        return self._completion(response, started)

    def count_tokens(
        self,
        messages: list[Message],
        *,
        system: str | None = None,
        model: str | None = None,
    ) -> int:
        """Ask the API how many input tokens this request would use. The model does not run.

        Counts are specific to a model, so the same model is named as for the real call.
        """
        kwargs: dict[str, Any] = {
            "model": resolve_model(self.name, model),
            "messages": self._messages(messages),
        }
        if system:
            kwargs["system"] = system
        return self.client.messages.count_tokens(**kwargs).input_tokens

    def stream(
        self,
        messages: list[Message],
        *,
        system: str | None = None,
        model: str | None = None,
        max_tokens: int = 64000,
    ) -> TextStream:
        endpoint, kwargs = self._request(messages, system, model, max_tokens)
        started = time.perf_counter()
        manager = endpoint.stream(**kwargs)
        stream = manager.__enter__()

        def chunks():
            try:
                yield from stream.text_stream
            except BaseException:
                manager.__exit__(None, None, None)
                raise

        def finish() -> Completion:
            try:
                return self._completion(stream.get_final_message(), started)
            finally:
                manager.__exit__(None, None, None)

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
        endpoint, kwargs = self._request(messages, system, model, max_tokens)
        started = time.perf_counter()
        response = endpoint.parse(output_format=schema, **kwargs)
        completion = self._completion(response, started)
        if completion.stop_reason in ("refusal", "max_tokens") or response.parsed_output is None:
            raise ValueError(
                f"no structured answer (stop_reason={completion.stop_reason}); "
                "the output may be cut off or declined"
            )
        return response.parsed_output, completion
