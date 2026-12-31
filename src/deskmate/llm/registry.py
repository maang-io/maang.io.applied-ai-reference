"""Choose the provider from the environment. Adding a provider means adding one entry here.

A name with a colon in it, `package.module:ClassName`, names an adapter class directly.
The provider adapter lab uses that form to run the labs on an adapter you wrote.
"""

from __future__ import annotations

import importlib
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


def load_adapter(path: str) -> type:
    """The adapter class named by `package.module:ClassName`. Nothing is instantiated."""
    module_name, _, class_name = path.partition(":")
    if not module_name or not class_name:
        raise ValueError(f"{path!r} is not an adapter path; write it as package.module:ClassName")
    try:
        module = importlib.import_module(module_name)
    except ImportError as error:
        raise ValueError(
            f"cannot import {module_name!r} ({error}); run from the repository root"
        ) from error
    try:
        return getattr(module, class_name)
    except AttributeError:
        raise ValueError(f"module {module_name!r} has no class {class_name!r}") from None


def get_provider(name: str | None = None) -> Provider:
    """The provider named by `name`, or by LLM_PROVIDER (default: anthropic).

    `name` is a key of PROVIDERS, or `package.module:ClassName` for an adapter class
    that is not registered. With DESKMATE_REPLAY=record or replay, calls go through
    the recordings folder.
    """
    name = name or os.environ.get("LLM_PROVIDER", "anthropic")
    if ":" in name:
        adapter = load_adapter(name)
        build, name = adapter, adapter.name  # recordings are filed under the class's own name
    elif name in PROVIDERS:
        build = PROVIDERS[name]
    else:
        raise ValueError(
            f"unknown provider {name!r}; choose one of {sorted(PROVIDERS)} "
            "or name a class as package.module:ClassName"
        )
    mode = os.environ.get("DESKMATE_REPLAY", "off")
    if mode == "replay":
        # Replay must work with no key, so the real client is never built.
        from .replay import ReplayProvider

        return ReplayProvider(_Named(name), _recordings_dir(), "replay")
    provider = build()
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
