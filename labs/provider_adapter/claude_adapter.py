"""Lab starter: the Claude adapter. Fill in the three methods.

The interface is in src/deskmate/llm/base.py and the neutral types are in
src/deskmate/llm/types.py. Read both before you start. Use the official `anthropic`
SDK (Messages API). The raw calls you need are in examples/raw_sdk/*_claude.py.

Check your work, with no key and at no cost:

    DESKMATE_ADAPTER=labs.provider_adapter.claude_adapter:ClaudeAdapter \\
        uv run pytest tests/test_wire.py -k claude

Then against the real API:

    DESKMATE_ADAPTER=labs.provider_adapter.claude_adapter:ClaudeAdapter \\
        uv run pytest --live tests/conformance -v
"""

from __future__ import annotations

import anthropic

from deskmate.llm.base import T, TextStream
from deskmate.llm.types import Completion, Message, ToolSpec

TODO = "is not written yet. See labs/provider_adapter/README.md."


class ClaudeAdapter:
    # The key of this provider in models.yml. `resolve_model(self.name, model)` turns
    # the `model` argument (None, a tier such as "small", or an exact name) into a model name.
    name = "anthropic"

    def __init__(self, client: anthropic.Anthropic | None = None):
        # Keep this signature: the tests pass in a client that talks to a fake server.
        # The zero-argument client reads ANTHROPIC_API_KEY.
        self.client = client or anthropic.Anthropic()

    def complete(
        self,
        messages: list[Message],
        *,
        system: str | None = None,
        model: str | None = None,
        max_tokens: int = 16000,
        tools: list[ToolSpec] | None = None,
    ) -> Completion:
        """One call to `client.messages.create`. Return a `Completion`.

        Request:
        - `system` is a parameter of its own. Leave it out when it is None.
        - A "user" or "assistant" Message becomes `{"role": ..., "content": ...}`.
        - An assistant Message whose `raw_provider` is "anthropic" is sent back with
          `content` set to its `raw` blocks, unchanged. Claude can attach thinking blocks
          to a turn, and they must go back exactly as they came.
        - An assistant Message without `raw` is rebuilt: a text block if it has content,
          then one `tool_use` block for each of its `tool_calls`.
        - "tool" Messages become `tool_result` blocks inside a user turn. All the results
          that answer one assistant turn go in the same user turn. Set `is_error` on the
          block when the Message has it.
        - A ToolSpec becomes `{"name", "description", "input_schema"}`.
        - Do not send `temperature`.

        Response:
        - `text`: the text of every "text" block, joined. Other block types can appear.
        - `tool_calls`: one ToolCall for each "tool_use" block. `arguments` is a dict.
        - `usage.input_tokens`: the total input. Claude reports cached tokens apart from
          `input_tokens`, so add `cache_read_input_tokens` and
          `cache_creation_input_tokens` to it. `usage.cached_input_tokens` is the
          `cache_read_input_tokens` figure.
        - `stop_reason`: map end_turn and stop_sequence to "end", max_tokens to
          "max_tokens", tool_use to "tool_calls", refusal to "refusal", and anything
          else to "other". A refusal is returned, not raised.
        - `model` and `provider` (your `name`), `latency_s` (seconds the call took),
          and `raw` (the response's `content` list, for the next turn).
        """
        raise NotImplementedError(f"ClaudeAdapter.complete {TODO}")

    def stream(
        self,
        messages: list[Message],
        *,
        system: str | None = None,
        model: str | None = None,
        max_tokens: int = 64000,
    ) -> TextStream:
        """The same call with the text delivered as it is produced. Return a `TextStream`.

        Build the request as in `complete`, with no tools, and open it with
        `client.messages.stream`. A `TextStream` takes two things:
        - an iterator that yields each piece of text as it arrives (`stream.text_stream`);
        - a function that is called once, after the last piece, and returns the
          `Completion` for the whole answer (build it from `stream.get_final_message()`,
          the same way as in `complete`).

        The pieces, joined, must equal the Completion's `text`. Close the stream when
        the function has run, and also when reading the pieces fails.
        """
        raise NotImplementedError(f"ClaudeAdapter.stream {TODO}")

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
        `client.messages.parse(output_format=schema, ...)`. Return the validated
        instance (`response.parsed_output`) and the `Completion`.

        Raise `ValueError` when there is no valid answer to return: the stop reason is
        "refusal" or "max_tokens", or `parsed_output` is None. Never return None.
        """
        raise NotImplementedError(f"ClaudeAdapter.structured {TODO}")
