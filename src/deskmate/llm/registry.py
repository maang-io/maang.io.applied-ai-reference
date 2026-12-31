"""Choose the provider from the environment. Adding a provider means adding one entry here."""

from __future__ import annotations

import os
from collections.abc import Callable

from .base import Provider


def _anthropic() -> Provider:
    from .anthropic_provider import AnthropicProvider

    return AnthropicProvider()


def _openai() -> Provider:
    from .openai_provider import OpenAIProvider

    return OpenAIProvider()


def _fake() -> Provider:
    from .fake import FakeProvider

    return FakeProvider()


PROVIDERS: dict[str, Callable[[], Provider]] = {
    "anthropic": _anthropic,
    "openai": _openai,
    "fake": _fake,
}


def get_provider(name: str | None = None) -> Provider:
    """The provider named by `name`, or by LLM_PROVIDER (default: anthropic).

    With DESKMATE_REPLAY=record or replay, calls go through the recordings folder.
    """
    name = name or os.environ.get("LLM_PROVIDER", "anthropic")
    if name not in PROVIDERS:
        raise ValueError(f"unknown provider {name!r}; choose one of {sorted(PROVIDERS)}")
    mode = os.environ.get("DESKMATE_REPLAY", "off")
    if mode == "replay":
        # Replay must work with no key, so the real client is never built.
        from .replay import ReplayProvider

        return ReplayProvider(_Named(name), _recordings_dir(), "replay")
    provider = PROVIDERS[name]()
    if mode == "record":
        from .replay import ReplayProvider

        return ReplayProvider(provider, _recordings_dir(), "record")
    return provider


def _recordings_dir() -> str:
    return os.environ.get("DESKMATE_RECORDINGS", "recordings")


class _Named:
    """Stands in for a provider during replay: it has the name and nothing else."""

    def __init__(self, name: str):
        self.name = name
