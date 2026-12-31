# The raw SDKs, side by side

Everything else in this repo calls a model through the adapter in `src/deskmate/llm/`. These
scripts are the exception: they call the provider SDKs directly, so you can see what the
adapter hides. Each concept has two files that follow each other almost line for line, one
for the `anthropic` SDK (Messages API) and one for the `openai` SDK (Chat Completions API).

| Concept | Claude | OpenAI |
|---|---|---|
| Messages, roles, a system prompt, and a second request that sends the conversation so far | `messages_claude.py` | `messages_openai.py` |
| Streaming: print text as it arrives, assemble the answer, read usage at the end | `streaming_claude.py` | `streaming_openai.py` |
| Structured output: a ticket triage with `urgency` and `product_area` | `structured_claude.py` | `structured_openai.py` |
| One tool call round trip with `get_order_status(order_id)` | `tool_call_claude.py` | `tool_call_openai.py` |
| Effort: how much the model reasons before it answers, low against the default, on eight policy questions | `effort_claude.py` | none |

```bash
uv run python examples/raw_sdk/messages_claude.py     # needs ANTHROPIC_API_KEY
uv run python examples/raw_sdk/messages_openai.py     # needs OPENAI_API_KEY
```

Each script makes one or two calls to the provider's small model. The model name is read from
[`models.yml`](../../src/deskmate/models.yml), which also holds the price.

## What has been checked, and what has not

- **The `*_claude.py` scripts** were run against the live Claude API on 2026-12-30, and they
  have offline tests.
- **The `*_openai.py` scripts have never been run against the live OpenAI API.** They are
  checked only by offline tests, against canned responses written from OpenAI's documented
  format. The tests prove that each script sends the request shape the SDK accepts and reads a
  response of the documented shape. They do not prove that the live API accepts the request.
  Run a script with your own key before you rely on it.

The offline tests need no key:

```bash
uv run pytest tests/test_raw_sdk_examples.py -v
```

## Probes (Claude only)

`probes/` holds five short scripts that show what the API really returns. They were run
live on 2026-12-30. They have no OpenAI versions and no offline tests.

| Script | Shows |
|---|---|
| `probes/raw_response.py message` | The whole response object of a simple call, as JSON |
| `probes/raw_response.py tool` | The whole response object when the model asks for a tool |
| `probes/stream_events.py` | Every raw event of one stream, in order |
| `probes/stream_cut_off.py` | What you hold when you stop reading a stream after three pieces |
| `probes/low_max_tokens.py 20` | The stop reason and the text when `max_tokens` is very low |
| `probes/structured_awkward.py` | What structured output returns for tickets that do not fit the schema |
