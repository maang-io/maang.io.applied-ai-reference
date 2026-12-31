# Adding a provider

A provider is one class with three methods. No lesson or lab changes when you add one.

1. **Write the adapter.** Create `src/deskmate/llm/<name>_provider.py` with a class that has
   a `name` and implements `complete`, `stream` and `structured` from
   [`base.py`](../src/deskmate/llm/base.py). Convert the neutral types in
   [`types.py`](../src/deskmate/llm/types.py) to the SDK's request, and the SDK's response
   back to a `Completion`. Use the provider's official SDK.

2. **Things to get right.**
   - `Usage.input_tokens` is the total input, cached tokens included. Some APIs report
     cached tokens separately and some include them; normalise to the total.
   - Map the provider's stop reasons to `end`, `max_tokens`, `tool_calls`, `refusal` or `other`.
   - Tool call arguments must come back as a parsed `dict`, never a JSON string.
   - If the provider attaches blocks to an assistant turn that must be sent back unchanged
     (reasoning blocks, for example), store them in `Completion.raw` and replay them when
     `Message.raw_provider` is your provider's name.
   - Send all tool results for one assistant turn back together.

   - Optional: if the API can count the tokens of a request without running the model, add
     `count_tokens(messages, *, system=None, model=None) -> int`. If it cannot, leave the
     method out or raise `NotImplementedError` with the reason. Callers check with
     `isinstance(provider, TokenCounter)`.

3. **Register it.** Add an entry to `PROVIDERS` in
   [`registry.py`](../src/deskmate/llm/registry.py).

4. **Add its models.** Add the provider to
   [`models.yml`](../src/deskmate/models.yml) with a default tier and prices.

5. **Prove it.** Add the name to `LIVE_PROVIDERS` in
   [`tests/conformance/test_contract.py`](../tests/conformance/test_contract.py) and run
   `uv run pytest --live`. All four contract tests must pass.

   While you are still writing the adapter, you can test the class before you register it.
   Name it in `DESKMATE_ADAPTER` as `package.module:ClassName`:
   `DESKMATE_ADAPTER=deskmate.llm.<name>_provider:<Class> uv run pytest --live tests/conformance -v`.
   If its `name` is `anthropic` or `openai`, the offline shape tests in `tests/test_wire.py`
   run against it too.

If the provider speaks the OpenAI Chat Completions protocol, you may not need an adapter at
all: set `OPENAI_BASE_URL` and use `LLM_PROVIDER=openai`.
