"""The contract every real provider must meet. These call the API and cost a few cents.

uv run pytest --live                      # every provider you have a key for
uv run pytest --live -k anthropic

To run the contract against an adapter class of your own, name it in DESKMATE_ADAPTER:

DESKMATE_ADAPTER=labs.provider_adapter.claude_adapter:ClaudeAdapter \\
    uv run pytest --live tests/conformance -v
"""

import os

import pytest
from pydantic import BaseModel, ConfigDict

from deskmate.llm import ToolSpec, get_provider, load_adapter, tool_result, user

LIVE_PROVIDERS = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}
# Read once, at import: the class under test when it is not one of the built-in providers.
ADAPTER = os.environ.get("DESKMATE_ADAPTER")

pytestmark = pytest.mark.live


@pytest.fixture(params=[ADAPTER] if ADAPTER else sorted(LIVE_PROVIDERS))
def llm(request):
    if ADAPTER:
        adapter = load_adapter(ADAPTER)
        key = LIVE_PROVIDERS.get(adapter.name)
        if key and not os.environ.get(key):
            pytest.skip(f"{key} is not set")
        return adapter()
    if not os.environ.get(LIVE_PROVIDERS[request.param]):
        pytest.skip(f"{LIVE_PROVIDERS[request.param]} is not set")
    return get_provider(request.param)


class Triage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    urgency: str
    mentions_brakes: bool


ORDER_TOOL = ToolSpec(
    name="get_order_status",
    description="Look up the shipping status of an order by its order number.",
    parameters={
        "type": "object",
        "properties": {"order_id": {"type": "string", "description": "For example KB-204817"}},
        "required": ["order_id"],
        "additionalProperties": False,
    },
)


def test_complete_returns_text_and_usage(llm):
    result = llm.complete([user("Reply with the single word: ready")], max_tokens=2000)
    assert "ready" in result.text.lower()
    assert result.usage.input_tokens > 0 and result.usage.output_tokens > 0
    assert result.stop_reason == "end"
    assert result.latency_s > 0


def test_stream_pieces_join_to_the_final_text(llm):
    stream = llm.stream([user("Count from 1 to 5, separated by spaces.")], max_tokens=2000)
    pieces = list(stream)
    assert pieces
    assert "".join(pieces) == stream.completion.text
    assert stream.completion.usage.output_tokens > 0


def test_structured_returns_a_validated_model(llm):
    triage, completion = llm.structured(
        [
            user(
                "Ticket: my front brake failed on a hill and I nearly crashed. Triage it. "
                "urgency is one of low, medium, high."
            )
        ],
        Triage,
        max_tokens=2000,
    )
    assert triage.urgency == "high"
    assert triage.mentions_brakes is True
    assert completion.usage.output_tokens > 0


def test_tool_round_trip(llm):
    system = "You are a support assistant. Use the tool to look up orders. Be brief."
    msgs = [user("What is the status of order KB-204817?")]
    first = llm.complete(msgs, system=system, tools=[ORDER_TOOL], max_tokens=2000)
    assert first.stop_reason == "tool_calls"
    call = first.tool_calls[0]
    assert call.name == "get_order_status"
    assert call.arguments["order_id"] == "KB-204817"

    msgs += [first.as_message(), tool_result(call, "Out for delivery, arriving today.")]
    second = llm.complete(msgs, system=system, tools=[ORDER_TOOL], max_tokens=2000)
    assert second.stop_reason == "end"
    assert "delivery" in second.text.lower()
