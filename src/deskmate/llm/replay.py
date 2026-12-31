"""Record model responses to disk and play them back.

record: call the real provider and save each response under recordings/.
replay: answer from the saved files and never call the provider. A request that
        was not recorded raises, so a replay run cannot spend money by accident.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .base import Provider, T, TextStream
from .types import Completion, Message, ToolCall, ToolSpec, Usage


class RecordingMissing(LookupError):
    pass


def _message_key(m: Message) -> dict[str, Any]:
    return {
        "role": m.role,
        "content": m.content,
        "tool_calls": [asdict(c) for c in m.tool_calls],
        "tool_call_id": m.tool_call_id,
        "is_error": m.is_error,
    }


def _dump(c: Completion) -> dict[str, Any]:
    d = asdict(c)
    d.pop("raw")  # provider objects are not stored; a replayed turn is rebuilt from text
    return d


def _load(d: dict[str, Any]) -> Completion:
    return Completion(
        text=d["text"],
        model=d["model"],
        provider=d["provider"],
        usage=Usage(**d["usage"]),
        tool_calls=[ToolCall(**c) for c in d["tool_calls"]],
        stop_reason=d["stop_reason"],
        latency_s=d["latency_s"],
    )


class ReplayProvider:
    def __init__(self, inner: Provider, directory: str | Path, mode: str):
        if mode not in ("record", "replay"):
            raise ValueError("mode must be 'record' or 'replay'")
        self.inner = inner
        self.name = inner.name
        self.dir = Path(directory) / inner.name
        self.mode = mode

    def _path(self, op: str, messages, system, model, extra: Any = None) -> Path:
        request = {
            "op": op,
            "system": system,
            "model": model,
            "messages": [_message_key(m) for m in messages],
            "extra": extra,
        }
        digest = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()[:16]
        return self.dir / f"{op}-{digest}.json"

    def _read(self, path: Path) -> dict[str, Any]:
        if not path.exists():
            raise RecordingMissing(
                f"no recording for this request ({path.name}). "
                "Run once with DESKMATE_REPLAY=record and a provider key to create it."
            )
        return json.loads(path.read_text(encoding="utf-8"))

    def _write(self, path: Path, data: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    def complete(
        self,
        messages: list[Message],
        *,
        system: str | None = None,
        model: str | None = None,
        max_tokens: int = 16000,
        tools: list[ToolSpec] | None = None,
    ) -> Completion:
        extra = [asdict(t) for t in tools] if tools else None
        path = self._path("complete", messages, system, model, extra)
        if self.mode == "replay":
            return _load(self._read(path)["completion"])
        result = self.inner.complete(
            messages, system=system, model=model, max_tokens=max_tokens, tools=tools
        )
        self._write(path, {"completion": _dump(result)})
        return result

    def count_tokens(
        self,
        messages: list[Message],
        *,
        system: str | None = None,
        model: str | None = None,
    ) -> int:
        path = self._path("count_tokens", messages, system, model)
        if self.mode == "replay":
            return self._read(path)["input_tokens"]
        count = self.inner.count_tokens(messages, system=system, model=model)
        self._write(path, {"input_tokens": count})
        return count

    def stream(
        self,
        messages: list[Message],
        *,
        system: str | None = None,
        model: str | None = None,
        max_tokens: int = 64000,
    ) -> TextStream:
        path = self._path("stream", messages, system, model)
        if self.mode == "replay":
            data = self._read(path)
            return TextStream(iter(data["chunks"]), lambda: _load(data["completion"]))
        live = self.inner.stream(messages, system=system, model=model, max_tokens=max_tokens)
        seen: list[str] = []

        def chunks():
            for piece in live:
                seen.append(piece)
                yield piece

        def finish() -> Completion:
            assert live.completion is not None
            self._write(path, {"chunks": seen, "completion": _dump(live.completion)})
            return live.completion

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
        path = self._path("structured", messages, system, model, schema.model_json_schema())
        if self.mode == "replay":
            data = self._read(path)
            return schema.model_validate(data["parsed"]), _load(data["completion"])
        parsed, completion = self.inner.structured(
            messages, schema, system=system, model=model, max_tokens=max_tokens
        )
        data = {"parsed": parsed.model_dump(mode="json"), "completion": _dump(completion)}
        self._write(path, data)
        return parsed, completion
