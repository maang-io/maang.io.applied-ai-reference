"""Offline tests for examples/raw_sdk.

Each script is run against a fake HTTP transport. The test checks the request the script
sends and that it reads a canned response. The canned responses follow each provider's
documented format; they are not recordings of real calls.

The `*_claude.py` scripts have also been run against the live API. The `*_openai.py`
scripts have not: these tests are the only check they have had.
"""

import importlib.util
import json
from pathlib import Path

import anthropic
import httpx2
import openai
from test_wire import claude_message, gpt_response, sse

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "raw_sdk"


def load(name):
    spec = importlib.util.spec_from_file_location(f"raw_sdk_{name}", EXAMPLES / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def claude_client(replies):
    seen = []
    replies = iter(replies)

    def handler(request):
        seen.append(json.loads(request.content))
        return next(replies)

    client = anthropic.Anthropic(
        api_key="test",
        max_retries=0,
        http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler)),
    )
    return client, seen


def openai_client(replies):
    seen = []
    replies = iter(replies)

    def handler(request):
        seen.append(json.loads(request.content))
        return next(replies)

    client = openai.OpenAI(
        api_key="test",
        max_retries=0,
        http_client=openai.DefaultHttpxClient(transport=httpx2.MockTransport(handler)),
    )
    return client, seen


def ok(body):
    return httpx2.Response(200, json=body)


def event_stream(payload):
    return httpx2.Response(200, content=payload, headers={"content-type": "text/event-stream"})


# ---------------------------------------------------------------- messages


def test_messages_claude(capsys):
    client, seen = claude_client(
        [
            ok(claude_message([{"type": "text", "text": "Yes, we ship to Canada."}])),
            ok(claude_message([{"type": "text", "text": "No, not to the UK."}])),
        ]
    )
    load("messages_claude").main(client)
    out = capsys.readouterr().out

    first, second = seen
    assert first["model"] == "claude-haiku-5-5"  # from models.yml
    assert first["system"].startswith("You are DeskMate")  # a parameter of its own
    assert first["messages"] == [
        {"role": "user", "content": "Do you ship to Canada, and will I pay duties?"}
    ]
    assert first["max_tokens"] == 16000
    assert "temperature" not in first
    # The second request carries the whole conversation.
    assert [m["role"] for m in second["messages"]] == ["user", "assistant", "user"]
    assert second["messages"][1]["content"] == "Yes, we ship to Canada."
    assert second["system"] == first["system"]
    assert "assistant: No, not to the UK." in out
    assert "stop:      end_turn" in out
    assert "usage:     10 in, 3 out" in out
    assert "messages sent in request 2: 3" in out


def test_messages_openai(capsys):
    client, seen = openai_client(
        [
            ok(gpt_response({"content": "Yes, we ship to Canada."})),
            ok(gpt_response({"content": "No, not to the UK."})),
        ]
    )
    load("messages_openai").main(client)
    out = capsys.readouterr().out

    first, second = seen
    assert first["model"] == "gpt-5-mini"  # from models.yml
    assert "system" not in first  # the system prompt is a message, not a parameter
    assert [m["role"] for m in first["messages"]] == ["system", "user"]
    assert first["messages"][0]["content"].startswith("You are DeskMate")
    assert first["max_completion_tokens"] == 16000
    assert [m["role"] for m in second["messages"]] == ["system", "user", "assistant", "user"]
    assert second["messages"][2]["content"] == "Yes, we ship to Canada."
    assert "assistant: No, not to the UK." in out
    assert "stop:      stop" in out
    assert "usage:     14 in, 3 out" in out
    assert "messages sent in request 2: 4" in out


# ---------------------------------------------------------------- streaming


def test_streaming_claude(capsys):
    start = claude_message([], stop_reason=None)
    start["usage"] = {"input_tokens": 10, "output_tokens": 0}
    events = [
        {"type": "message_start", "message": start},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Le"}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "ft."}},
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "usage": {"output_tokens": 3},
        },
        {"type": "message_stop"},
    ]
    client, seen = claude_client([event_stream(sse(events))])
    load("streaming_claude").main(client)
    out = capsys.readouterr().out

    assert seen[0]["stream"] is True
    assert seen[0]["max_tokens"] == 64000
    assert seen[0]["messages"][0]["content"].startswith("Which pedal has the reverse thread?")
    assert out.startswith("Left.")
    assert "pieces:    2" in out
    assert "joined == final text: True" in out
    assert "stop:      end_turn" in out
    assert "usage:     10 in, 3 out" in out


def test_streaming_openai(capsys):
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
        chunk({"content": "Le"}),
        chunk({"content": "ft."}),
        chunk({}, "stop"),
        usage,
    ]
    payload = "".join(f"data: {json.dumps(p)}\n\n" for p in parts) + "data: [DONE]\n\n"
    client, seen = openai_client([event_stream(payload)])
    load("streaming_openai").main(client)
    out = capsys.readouterr().out

    assert seen[0]["stream"] is True
    assert seen[0]["stream_options"] == {"include_usage": True}
    assert [m["role"] for m in seen[0]["messages"]] == ["system", "user"]
    assert out.startswith("Left.")
    assert "pieces:    2" in out
    assert "characters in the joined text: 5" in out
    assert "stop:      stop" in out
    assert "usage:     14 in, 3 out" in out


# ---------------------------------------------------------------- structured output


def test_structured_claude(capsys):
    body = claude_message(
        [{"type": "text", "text": '{"urgency": "high", "product_area": "brakes"}'}]
    )
    client, seen = claude_client([ok(body)])
    load("structured_claude").main(client)
    out = capsys.readouterr().out

    fmt = seen[0]["output_config"]["format"]
    assert fmt["type"] == "json_schema"
    assert fmt["schema"]["properties"]["urgency"]["enum"] == ["low", "medium", "high"]
    assert fmt["schema"]["additionalProperties"] is False
    assert "parsed:    Triage(urgency='high', product_area='brakes')" in out


def test_structured_openai(capsys):
    body = gpt_response({"content": '{"urgency": "high", "product_area": "brakes"}'})
    client, seen = openai_client([ok(body)])
    load("structured_openai").main(client)
    out = capsys.readouterr().out

    fmt = seen[0]["response_format"]
    assert fmt["type"] == "json_schema"
    assert fmt["json_schema"]["strict"] is True
    assert fmt["json_schema"]["schema"]["properties"]["urgency"]["enum"] == [
        "low",
        "medium",
        "high",
    ]
    assert "parsed:    Triage(urgency='high', product_area='brakes')" in out


# ---------------------------------------------------------------- one tool call


def test_tool_call_claude(capsys):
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
    final = claude_message([{"type": "text", "text": "It is due on Thursday."}])
    client, seen = claude_client([ok(tool_turn), ok(final)])
    load("tool_call_claude").main(client)
    out = capsys.readouterr().out

    first, second = seen
    assert first["tools"][0]["name"] == "get_order_status"
    assert first["tools"][0]["input_schema"]["required"] == ["order_id"]
    assert "tool_choice" not in first
    sent = second["messages"]
    assert [m["role"] for m in sent] == ["user", "assistant", "user"]
    # The assistant turn goes back unchanged, thinking block included.
    assert [b["type"] for b in sent[1]["content"]] == ["thinking", "tool_use"]
    assert sent[2]["content"] == [
        {
            "type": "tool_result",
            "tool_use_id": "toolu_1",
            "content": "Left the warehouse on Monday. With the carrier. Due on Thursday.",
        }
    ]
    assert second["tools"] == first["tools"]  # the tools are sent again
    assert "stop:        tool_use" in out
    assert "tool call:   get_order_status {'order_id': 'KB-204817'} (id toolu_1)" in out
    assert "assistant:   It is due on Thursday." in out


def test_tool_call_openai(capsys):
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
    final = gpt_response({"content": "It is due on Thursday."})
    client, seen = openai_client([ok(tool_turn), ok(final)])
    load("tool_call_openai").main(client)
    out = capsys.readouterr().out

    first, second = seen
    assert first["tools"][0]["type"] == "function"
    assert first["tools"][0]["function"]["parameters"]["required"] == ["order_id"]
    sent = second["messages"]
    assert [m["role"] for m in sent] == ["system", "user", "assistant", "tool"]
    assert sent[2]["tool_calls"][0]["id"] == "call_1"
    assert sent[2]["tool_calls"][0]["function"]["arguments"] == '{"order_id": "KB-204817"}'
    assert sent[3] == {
        "role": "tool",
        "tool_call_id": "call_1",
        "content": "Left the warehouse on Monday. With the carrier. Due on Thursday.",
    }
    assert "stop:        tool_calls" in out
    assert 'tool call:   get_order_status {"order_id": "KB-204817"} (id call_1)' in out
    assert "assistant:   It is due on Thursday." in out


def test_no_example_names_a_model():
    for path in EXAMPLES.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert "resolve_model(" in text, path.name
        assert "claude-" not in text and "gpt-" not in text, path.name


# ---------------------------------------------------------------- effort


def test_effort_claude_sends_low_effort_then_the_default(capsys):
    module = load("effort_claude")
    n = len(module.QUESTIONS)
    # Every canned reply answers "0", so only the questions whose answer is 0 count as right.
    reply = claude_message(
        [
            {"type": "thinking", "thinking": "", "signature": "sig"},
            {"type": "text", "text": "Nothing is taken.\nANSWER: $0.00"},
        ]
    )
    client, seen = claude_client([ok(reply)] * (2 * n))
    module.main(client, runs=1)
    out = capsys.readouterr().out

    low, default = seen[:n], seen[n:]
    assert all(request["output_config"] == {"effort": "low"} for request in low)
    assert all("output_config" not in request for request in default)  # the model's own default
    assert all("thinking" not in request and "temperature" not in request for request in seen)
    assert low[0]["model"] == "claude-haiku-5-5"  # from models.yml
    assert '<article name="returns">' in low[0]["system"]
    right = sum(expected == "0" for _, expected in module.QUESTIONS)
    assert f"low        1    {right}/{n}" in out
    assert f"default    1    {right}/{n}" in out
    assert f"{n}/{n}" in out  # every canned reply carried a thinking block


def test_effort_claude_reads_the_last_answer_line():
    final_answer = load("effort_claude").final_answer
    assert final_answer("Label $35 plus $8.\nANSWER: $43") == "43"
    assert final_answer("ANSWER: 1,138.00") == "1138"
    assert final_answer("ANSWER: No.") == "no"
    assert final_answer("answer: Not available") == "not available"
    assert final_answer("No final line here") == ""
