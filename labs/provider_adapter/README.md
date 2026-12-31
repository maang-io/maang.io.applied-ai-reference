# Lab: write the provider adapter

Every lab in this repo calls a model through one small interface with three operations:
`complete` (with optional tools), `stream` and `structured`. In this lab you write the two
classes behind it, one for Claude and one for OpenAI.

The finished adapters are in [`src/deskmate/llm/`](../../src/deskmate/llm/)
(`anthropic_provider.py` and `openai_provider.py`). Write yours first, then compare.

## What is here

| File | What it is |
|---|---|
| `claude_adapter.py` | Starter: `ClaudeAdapter`, three methods that raise `NotImplementedError` |
| `openai_adapter.py` | Starter: `OpenAIAdapter`, the same three methods |
| `try_it.py` | Runs the three operations through the adapter named by `LLM_PROVIDER` |

The docstring of each method says what the request must look like and what to return.

## Before you write anything

1. Read [`src/deskmate/llm/base.py`](../../src/deskmate/llm/base.py) (the interface) and
   [`src/deskmate/llm/types.py`](../../src/deskmate/llm/types.py) (the types every adapter
   converts to and from).
2. Read the raw calls in [`examples/raw_sdk/`](../../examples/raw_sdk/). Your adapter makes
   the same calls.
3. See the flow with the fake provider. It costs nothing:

   ```bash
   LLM_PROVIDER=fake uv run python labs/provider_adapter/try_it.py
   ```

## Check your adapter with no key

The shape tests run your class against a fake HTTP server. They check the request you build
and that you read a canned response correctly. Nothing is sent to a provider.

```bash
DESKMATE_ADAPTER=labs.provider_adapter.claude_adapter:ClaudeAdapter \
    uv run pytest tests/test_wire.py -k claude

DESKMATE_ADAPTER=labs.provider_adapter.openai_adapter:OpenAIAdapter \
    uv run pytest tests/test_wire.py -k openai
```

`DESKMATE_ADAPTER` names the class under test as `package.module:ClassName`. Run the
commands from the repository root. Before you write anything, the Claude starter fails six
tests and the OpenAI starter fails four, each with a line like this:

```
NotImplementedError: ClaudeAdapter.complete is not written yet. See labs/provider_adapter/README.md.
```

Work through them in this order: `complete` with text only, `stream`, `structured`, then
`complete` with tools. Two Claude tests and one OpenAI test are skipped for your class. They cover token
counting and the fallback option, which the adapters in `src/` have and this lab does not ask for.

## Check it against the real API

The contract tests make five small calls for each provider. See
[`models.yml`](../../src/deskmate/models.yml) for the price of the model they use.

```bash
DESKMATE_ADAPTER=labs.provider_adapter.claude_adapter:ClaudeAdapter \
    uv run pytest --live tests/conformance -v      # needs ANTHROPIC_API_KEY

DESKMATE_ADAPTER=labs.provider_adapter.openai_adapter:OpenAIAdapter \
    uv run pytest --live tests/conformance -v      # needs OPENAI_API_KEY
```

All four tests must pass: text and usage, streaming, structured output, and a full tool
round trip.

## Use it

`LLM_PROVIDER` takes the same `package.module:ClassName` form, so every other lab can run on
your adapter:

```bash
LLM_PROVIDER=labs.provider_adapter.claude_adapter:ClaudeAdapter \
    uv run python labs/provider_adapter/try_it.py

LLM_PROVIDER=labs.provider_adapter.claude_adapter:ClaudeAdapter \
    uv run python -m deskmate.hello "Can I return a bike after 20 days?"
```

## Done when

- [ ] `tests/test_wire.py -k claude` passes with your `ClaudeAdapter`.
- [ ] `tests/test_wire.py -k openai` passes with your `OpenAIAdapter`.
- [ ] The four contract tests pass with `--live` for each provider you have a key for.
- [ ] `deskmate.hello` answers through your adapter.

## A recorded run is no use here

Other labs let you replay a recorded run with `DESKMATE_REPLAY=replay`. This lab does not.
In replay mode the answers come from files and the adapter is never called, so a replay
would pass with the methods still unwritten. The shape tests are this lab's way to work with
no key: they run your code.
