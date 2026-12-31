"""Offline shape tests.

Each adapter is run against a fake HTTP transport. The test checks the request the
adapter builds and that a canned response is read correctly. The canned responses
follow each provider's documented format; they are not recordings of real calls.

To run these against an adapter class of your own, name it in DESKMATE_ADAPTER. The class
replaces the built-in adapter that has the same `name`; the other provider's tests still
run against the built-in one.

DESKMATE_ADAPTER=labs.provider_adapter.claude_adapter:ClaudeAdapter \\
    uv run pytest tests/test_wire.py -k claude
"""

import json
import os

import anthropic
import httpx2
import openai
import pytest
from pydantic import BaseModel, ConfigDict

from deskmate.llm import Message, ToolCall, ToolSpec, load_adapter, tool_result, user
from deskmate.llm.anthropic_provider import AnthropicProvider
from deskmate.llm.openai_provider import OpenAIProvider

ADAPTER = os.environ.get("DESKMATE_ADAPTER")  # read once, at import
_TARGET = load_adapter(ADAPTER) if ADAPTER else None


def adapter_for(builtin):
    """The class under test: the built-in one, or yours when it has the same `name`."""
    return _TARGET if _TARGET is not None and _TARGET.name == builtin.name else builtin


# Some tests cover things the lab does not ask for (token counting, the fallback option).
# They run for the adapters in this repo and are skipped for a class of your own.
reference_only = pytest.mark.skipif(
    _TARGET is not None and not _TARGET.__module__.startswith("deskmate."),
    reason="not part of the provider adapter lab",
)

ORDER_TOOL = ToolSpec(
    name="get_order_status",
    description="Look up the shipping status of an order by its order number.",
    parameters={
        "type": "object",
        "properties": {"order_id": {"type": "string"}},
        "required": ["order_id"],
        "additionalProperties": False,
    },
)


class Triage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    urgency: str
    product_area: str


def sse(events):
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)


# ---------------------------------------------------------------- Claude


def claude(handler):
    seen = []

    def wrapped(request):
        seen.append(json.loads(request.content))
        seen[-1]["_path"] = request.url.path
        seen[-1]["_beta"] = request.headers.get("anthropic-beta", "")
        return handler(seen[-1])

    client = anthropic.Anthropic(
        api_key="test",
        max_retries=0,
        http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(wrapped)),
    )
    return adapter_for(AnthropicProvider)(client), seen


def claude_message(content, stop_reason="end_turn", model="claude-haiku-5-5"):
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {
            "input_tokens": 10,
            "output_tokens": 3,
            "cache_read_input_tokens": 4,
            "cache_creation_input_tokens": 0,
        },
    }


def test_claude_complete():
    body = claude_message([{"type": "text", "text": "Hello"}])
    llm, seen = claude(lambda req: httpx2.Response(200, json=body))
    result = llm.complete([user("hi")], system="be brief")

    assert seen[0]["model"] == "claude-haiku-5-5"
    assert seen[0]["system"] == "be brief"
    assert seen[0]["messages"] == [{"role": "user", "content": "hi"}]
    assert "temperature" not in seen[0]
    assert "fallbacks" not in seen[0]
    assert result.text == "Hello"
    assert result.stop_reason == "end"
    assert (result.usage.input_tokens, result.usage.cached_input_tokens) == (14, 4)
    assert result.usage.output_tokens == 3


def test_claude_tool_round_trip():
    tool_turn = claude_message(
        [
            {"type": "thinking", "thinking": "", "signature": "sig"},
            {
                "type": "tool_use",
                "id": "toolu_1",
                "name": "get_order_status",
                "input": {"order_id": "KB-204817"},
            },
        ],
        stop_reason="tool_use",
    )
    final = claude_message([{"type": "text", "text": "It shipped."}])
    replies = iter([tool_turn, final])
    llm, seen = claude(lambda req: httpx2.Response(200, json=next(replies)))

    msgs = [user("where is KB-204817?")]
    first = llm.complete(msgs, tools=[ORDER_TOOL])
    assert first.stop_reason == "tool_calls"
    call = first.tool_calls[0]
    assert (call.name, call.arguments) == ("get_order_status", {"order_id": "KB-204817"})
    assert seen[0]["tools"][0]["input_schema"] == ORDER_TOOL.parameters

    msgs += [first.as_message(), tool_result(call, "shipped")]
    second = llm.complete(msgs, tools=[ORDER_TOOL])
    assert second.text == "It shipped."

    sent = seen[1]["messages"]
    # The assistant turn goes back unchanged, thinking block included.
    assert [b["type"] for b in sent[1]["content"]] == ["thinking", "tool_use"]
    assert sent[1]["content"][0]["signature"] == "sig"
    assert sent[2] == {
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "shipped"}],
    }


def test_claude_groups_parallel_tool_results_in_one_message():
    body = claude_message([{"type": "text", "text": "Both shipped."}])
    llm, seen = claude(lambda req: httpx2.Response(200, json=body))

    a, b = ToolCall("t1", "x", {}), ToolCall("t2", "x", {})
    llm.complete(
        [
            user("q"),
            Message("assistant", tool_calls=[a, b]),
            tool_result(a, "1"),
            tool_result(b, "2", is_error=True),
        ]
    )
    out = seen[0]["messages"]
    assert len(out) == 3
    assert [r["tool_use_id"] for r in out[2]["content"]] == ["t1", "t2"]
    assert out[2]["content"][1]["is_error"] is True


def test_claude_stream():
    start = claude_message([], stop_reason=None)
    start["usage"] = {"input_tokens": 10, "output_tokens": 0}
    events = [
        {"type": "message_start", "message": start},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hel"}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "lo"}},
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "usage": {"output_tokens": 3},
        },
        {"type": "message_stop"},
    ]
    llm, seen = claude(
        lambda req: httpx2.Response(
            200, content=sse(events), headers={"content-type": "text/event-stream"}
        )
    )
    stream = llm.stream([user("hi")])
    assert list(stream) == ["Hel", "lo"]
    assert seen[0]["stream"] is True
    assert stream.completion.text == "Hello"
    assert stream.completion.usage.output_tokens == 3
    assert stream.completion.stop_reason == "end"


def test_claude_structured():
    body = claude_message(
        [{"type": "text", "text": '{"urgency": "high", "product_area": "brakes"}'}]
    )
    llm, seen = claude(lambda req: httpx2.Response(200, json=body))
    triage, completion = llm.structured([user("brakes failed")], Triage)

    fmt = seen[0]["output_config"]["format"]
    assert fmt["type"] == "json_schema"
    assert set(fmt["schema"]["properties"]) == {"urgency", "product_area"}
    assert triage == Triage(urgency="high", product_area="brakes")
    assert completion.usage.output_tokens == 3


@reference_only
def test_claude_larger_models_ask_for_server_fallback():
    body = claude_message([{"type": "text", "text": "ok"}], model="claude-opus-5-5")
    llm, seen = claude(lambda req: httpx2.Response(200, json=body))
    llm.complete([user("hi")], model="large")

    assert seen[0]["model"] == "claude-opus-5-5"
    assert seen[0]["fallbacks"] == "default"
    assert "server-side-fallback-2026-07-01" in seen[0]["_beta"]


@reference_only
def test_claude_count_tokens():
    llm, seen = claude(lambda req: httpx2.Response(200, json={"input_tokens": 42}))
    count = llm.count_tokens([user("Where is order KB-204817?")], system="be brief")

    assert count == 42
    assert seen[0]["_path"] == "/v1/messages/count_tokens"
    assert seen[0]["model"] == "claude-haiku-5-5"
    assert seen[0]["system"] == "be brief"
    assert seen[0]["messages"] == [{"role": "user", "content": "Where is order KB-204817?"}]
    assert "max_tokens" not in seen[0]  # nothing is generated, so there is no output cap


def test_claude_refusal_is_reported_not_raised():
    body = claude_message([], stop_reason="refusal")
    llm, _ = claude(lambda req: httpx2.Response(200, json=body))
    result = llm.complete([user("hi")])
    assert result.stop_reason == "refusal" and result.text == ""


# ---------------------------------------------------------------- OpenAI


def gpt(handler):
    seen = []

    def wrapped(request):
        seen.append(json.loads(request.content))
        return handler(seen[-1])

    client = openai.OpenAI(
        api_key="test",
        max_retries=0,
        http_client=openai.DefaultHttpxClient(transport=httpx2.MockTransport(wrapped)),
    )
    return adapter_for(OpenAIProvider)(client), seen


def gpt_response(message, finish_reason="stop"):
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 0,
        "model": "gpt-5-mini",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", **message},
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": 14,
            "completion_tokens": 3,
            "total_tokens": 17,
            "prompt_tokens_details": {"cached_tokens": 4},
        },
    }


def test_openai_complete():
    llm, seen = gpt(lambda req: httpx2.Response(200, json=gpt_response({"content": "Hello"})))
    result = llm.complete([user("hi")], system="be brief")

    assert seen[0]["model"] == "gpt-5-mini"
    assert seen[0]["messages"] == [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "hi"},
    ]
    assert seen[0]["max_completion_tokens"] == 16000
    assert result.text == "Hello" and result.stop_reason == "end"
    assert (result.usage.input_tokens, result.usage.cached_input_tokens) == (14, 4)


def test_openai_tool_round_trip():
    tool_turn = gpt_response(
        {
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "get_order_status",
                        "arguments": '{"order_id": "KB-204817"}',
                    },
                }
            ],
        },
        finish_reason="tool_calls",
    )
    replies = iter([tool_turn, gpt_response({"content": "It shipped."})])
    llm, seen = gpt(lambda req: httpx2.Response(200, json=next(replies)))

    msgs = [user("where is KB-204817?")]
    first = llm.complete(msgs, tools=[ORDER_TOOL])
    call = first.tool_calls[0]
    assert first.stop_reason == "tool_calls"
    assert call.arguments == {"order_id": "KB-204817"}
    assert seen[0]["tools"][0]["function"]["parameters"] == ORDER_TOOL.parameters

    msgs += [first.as_message(), tool_result(call, "shipped")]
    assert llm.complete(msgs, tools=[ORDER_TOOL]).text == "It shipped."
    sent = seen[1]["messages"]
    assert sent[1]["tool_calls"][0]["id"] == "call_1"
    assert json.loads(sent[1]["tool_calls"][0]["function"]["arguments"]) == call.arguments
    assert sent[2] == {"role": "tool", "tool_call_id": "call_1", "content": "shipped"}


def test_openai_stream():
    def chunk(delta, finish=None):
        return {
            "id": "c",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "gpt-5-mini",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }

    usage = {
        "id": "c",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "gpt-5-mini",
        "choices": [],
        "usage": {"prompt_tokens": 14, "completion_tokens": 3, "total_tokens": 17},
    }
    parts = [
        chunk({"role": "assistant", "content": ""}),
        chunk({"content": "Hel"}),
        chunk({"content": "lo"}),
        chunk({}, "stop"),
        usage,
    ]
    payload = "".join(f"data: {json.dumps(p)}\n\n" for p in parts) + "data: [DONE]\n\n"
    llm, seen = gpt(
        lambda req: httpx2.Response(
            200, content=payload, headers={"content-type": "text/event-stream"}
        )
    )
    stream = llm.stream([user("hi")])
    assert list(stream) == ["Hel", "lo"]
    assert seen[0]["stream_options"] == {"include_usage": True}
    assert stream.completion.text == "Hello"
    assert stream.completion.usage.output_tokens == 3
    assert stream.completion.stop_reason == "end"


def test_openai_structured():
    body = gpt_response({"content": '{"urgency": "high", "product_area": "brakes"}'})
    llm, seen = gpt(lambda req: httpx2.Response(200, json=body))
    triage, _ = llm.structured([user("brakes failed")], Triage)

    assert seen[0]["response_format"]["type"] == "json_schema"
    assert triage == Triage(urgency="high", product_area="brakes")


@reference_only
def test_openai_count_tokens_says_why_it_cannot():
    llm, seen = gpt(lambda req: None)
    with pytest.raises(NotImplementedError, match="no token counting endpoint"):
        llm.count_tokens([user("hi")])
    assert seen == []  # nothing was sent
