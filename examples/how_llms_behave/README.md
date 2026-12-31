# Scripts for "How LLMs Behave"

These are the short scripts whose output the lessons of the topic "How LLMs Behave" show.
Each one makes a few live calls, so each needs a provider key. Run them from the repo root:

```bash
uv run python examples/how_llms_behave/stateless.py
```

| Script | Lesson | What it shows |
|---|---|---|
| `stateless.py` | Tokens and the Context Window | The model keeps nothing between calls: a follow-up sent alone, then with the earlier turns |
| `variation.py` | Sampling and Why Output Varies | The same question sent five times |
| `temperature_keyword.py` | Sampling and Why Output Varies | Passing `temperature` to the SDK call |
| `temperature.py` | Sampling and Why Output Varies | Sending `temperature` in the request body anyway |
| `output_tokens.py` | What a Call Costs and How Long It Takes | Visible words next to billed output tokens |
| `effort.py` | What a Call Costs and How Long It Takes | The same question at two effort settings, through the raw SDK |
| `latency.py` | What a Call Costs and How Long It Takes | Time to the first chunk and total time for three prompts |

They were added to the repository after the `lab-101-010` tag, so they are on `main` and in
later tags, not in that tag. Their outputs in the lessons are from runs made on 2026-12-30.
Your own output will differ, because model output varies between runs.
