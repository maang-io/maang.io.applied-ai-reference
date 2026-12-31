"""Lab starter: the OpenAI adapter. Fill in the three methods.

The interface is in src/deskmate/llm/base.py and the neutral types are in
src/deskmate/llm/types.py. Read both before you start. Use the official `openai` SDK
(Chat Completions API). The raw calls you need are in examples/raw_sdk/*_openai.py.

Check your work, with no key and at no cost:

    DESKMATE_ADAPTER=labs.provider_adapter.openai_adapter:OpenAIAdapter \\
        uv run pytest tests/test_wire.py -k openai

Then against the real API:

    DESKMATE_ADAPTER=labs.provider_adapter.openai_adapter:OpenAIAdapter \\
        uv run pytest --live tests/conformance -v
"""

from __future__ import annotations

import openai

from deskmate.llm.base import T, TextStream
from deskmate.llm.types import Completion, Message, ToolSpec

TODO = "is not written yet. See labs/provider_adapter/README.md."


class OpenAIAdapter:
    # The key of this provider in models.yml. `resolve_model(self.name, model)` turns
    # the `model` argument (None, a tier such as "small", or an exact name) into a model name.
    name = "openai"

    def __init__(self, client: openai.OpenAI | None = None):
        # Keep this signature: the tests pass in a client that talks to a fake server.
        # The zero-argument client reads OPENAI_API_KEY and, if set, OPENAI_BASE_URL.
        self.client = client or openai.OpenAI()

    def complete(
        self,
        messages: list[Message],
        *,
        system: str | None = None,
        model: str | None = None,
        max_tokens: int = 16000,
        tools: list[ToolSpec] | None = None,
    ) -> Completion:
        """One call to `client.chat.completions.create`. Return a `Completion`.

        Request:
        - `system` becomes the first message, `{"role": "system", "content": system}`.
          Leave it out when it is None.
        - A "user" Message becomes `{"role": "user", "content": ...}`.
        - An "assistant" Message becomes `{"role": "assistant", "content": ...}`
          (content None when the text is empty). If it has `tool_calls`, add them as
          `{"id", "type": "function", "function": {"name", "arguments"}}`, with
          `arguments` as a JSON string.
        - A "tool" Message becomes `{"role": "tool", "tool_call_id": ..., "content": ...}`,
          one message for each result.
        - A ToolSpec becomes `{"type": "function", "function": {"name", "description",
          "parameters"}}`.
        - The output limit is sent as `max_completion_tokens`.

        Response (read `response.choices[0]`):
        - `text`: `message.content`, or "" when it is None.
        - `tool_calls`: one ToolCall for each entry of `message.tool_calls`. Parse
          `function.arguments` with `json.loads`: `arguments` must be a dict.
        - `usage.input_tokens` is `prompt_tokens` (it already includes cached tokens),
          `usage.output_tokens` is `completion_tokens`, and `usage.cached_input_tokens`
          is `prompt_tokens_details.cached_tokens` when it is there.
        - `stop_reason`: map the finish reason stop to "end", length to "max_tokens",
          tool_calls to "tool_calls", content_filter to "refusal", and anything else to
          "other". If `message.refusal` is set, the stop reason is "refusal".
        - `model` and `provider` (your `name`), and `latency_s` (seconds the call took).
        """
        raise NotImplementedError(f"OpenAIAdapter.complete {TODO}")

    def stream(
        self,
        messages: list[Message],
        *,
        system: str | None = None,
        model: str | None = None,
        max_tokens: int = 64000,
    ) -> TextStream:
        """The same call with the text delivered as it is produced. Return a `TextStream`.

        Build the request as in `complete`, with no tools, and add `stream=True` and
        `stream_options={"include_usage": True}`. A `TextStream` takes two things:
        - an iterator that yields each piece of text as it arrives (`delta.content` of
          each chunk that has one);
        - a function that is called once, after the last piece, and returns the
          `Completion` for the whole answer.

        Nothing assembles the chunks for you. While you yield the pieces, keep them, the
        finish reason (on the last chunk that has a choice) and the usage (on a final
        chunk whose `choices` list is empty). The pieces, joined, are the Completion's
        `text`.
        """
        raise NotImplementedError(f"OpenAIAdapter.stream {TODO}")

    def structured(
        self,
        messages: list[Message],
        schema: type[T],
        *,
        system: str | None = None,
        model: str | None = None,
        max_tokens: int = 16000,
    ) -> tuple[T, Completion]:
        """One call whose answer is an instance of `schema`, a Pydantic model class.

        Build the request as in `complete`, with no tools, and send it with
        `client.chat.completions.parse(response_format=schema, ...)`. Return the
        validated instance (`response.choices[0].message.parsed`) and the `Completion`.

        Raise `ValueError` when `parsed` is None (the model refused, or the output was
        cut off). Never return None.
        """
        raise NotImplementedError(f"OpenAIAdapter.structured {TODO}")
