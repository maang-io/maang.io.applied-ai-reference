# DeskMate — reference code for the Applied AI Engineer course

This is the runnable code behind the **maang.io Applied AI Engineer** course, which takes an
experienced software engineer to an applied AI engineering role.

Through the course you build **DeskMate**, a support assistant for a fictional online bike
shop called Kestrel Bikes. Each lab adds one piece: an eval harness, retrieval, tools,
structured extraction, a cost budget. This repo grows the same way, one lab at a time.

> **Status:** early. It has the provider adapter, the model catalogue, sample data and six
> labs (setup, the token and cost meter, the provider adapter, prompts as files, the eval
> harness, semantic search). More labs are added as the course lessons are written.

> **How to use it:** do each lab yourself first, then compare with the code here. The
> skill the course teaches is building and measuring. Copying skips both.

## Run it

You need Python 3.11 or later and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/maang-io/maang.io.applied-ai-reference
cd maang.io.applied-ai-reference
uv sync
uv run pytest              # offline tests: no key needed, nothing is spent
```

Make your first call:

```bash
cp .env.example .env       # then put one provider key in .env
set -a; source .env; set +a
uv run python -m deskmate.hello "Can I return a bike after 20 days?"
```

It prints the answer, then the tokens used, the cost and the time taken.

No key yet? Use the built-in fake provider to see the flow for free:

```bash
LLM_PROVIDER=fake uv run python -m deskmate.hello "Can I return a bike after 20 days?"
```

## Run the eval

```bash
LLM_PROVIDER=fake uv run python -m deskmate.evals      # free: the fake provider should fail
uv run python -m deskmate.evals                        # your provider, code graders only
uv run python -m deskmate.evals --judge                # add the model grader
uv run python -m deskmate.evals --show safety-e30      # one case: the answer and each grade
uv run python -m deskmate.evals --save answers.jsonl   # every answer and grade, to check by hand
uv run python -m deskmate.evals --answers answers.jsonl --judge   # grade those saved answers again
```

The dataset is [data/evals/support-v0.jsonl](data/evals/support-v0.jsonl): 20 cases, of which
10 are normal questions, 6 are edge cases and 4 are traps.

No key? Replay the run that is recorded in `recordings/` (one real run, made on 2026-12-30
with the default Claude model in `models.yml`):

```bash
DESKMATE_REPLAY=replay uv run python -m deskmate.evals --judge
```

It prints the same table every time, because nothing is sent to a model. Your own live run
will differ a little: model output varies from run to run.

## Count tokens and meter the cost

```bash
uv run python -m deskmate.tokens "KB-204817" --file data/helpdocs/returns.md   # characters, words, tokens
uv run python -m deskmate.tokens --system        # the DeskMate v0 prompt against the context size
uv run python -m deskmate.meter                  # five questions, then the ledger: tokens, cost, time
uv run python -m deskmate.meter --budget 0.0006  # stop before the call that would pass $0.0006
uv run python -m deskmate.meter --stream         # also time the first chunk of each answer
uv run python -m deskmate.meter --ledger ledger.jsonl "How do I start a return?"
```

`deskmate.meter` wraps any provider in a `MeteredProvider`. Every call adds a row to a ledger
(tokens, cost from `models.yml`, time), and with a budget set it raises `BudgetExceeded`
before sending a call the budget does not allow.

No key? The fake provider shows the flow with estimated tokens and a cost of zero. The replay
shows one real run, recorded on 2026-12-30 with the default Claude model in `models.yml`:

```bash
LLM_PROVIDER=fake uv run python -m deskmate.meter
DESKMATE_REPLAY=replay uv run python -m deskmate.meter
DESKMATE_REPLAY=replay uv run python -m deskmate.meter --budget 0.0006
```

In a replay the tokens and costs are the recorded ones. The times are near zero, because
nothing is sent.

## The raw SDKs, and writing the adapter yourself

[examples/raw_sdk/](examples/raw_sdk/) shows the Claude and OpenAI SDKs side by side, with no
adapter in between: messages and a system prompt, streaming, structured output and one tool
call. It is the only place in this repo that calls an SDK outside the adapters.

```bash
uv run python examples/raw_sdk/messages_claude.py     # needs ANTHROPIC_API_KEY
uv run python examples/raw_sdk/tool_call_openai.py    # needs OPENAI_API_KEY
uv run pytest tests/test_raw_sdk_examples.py -v       # the same scripts against canned responses
```

The Claude scripts were run against the live API on 2026-12-30. The OpenAI scripts have been
checked only against canned responses, never the live API.

[labs/provider_adapter/](labs/provider_adapter/) is the starter for writing the adapter
yourself: two classes whose three methods raise `NotImplementedError`. Name your class in
`DESKMATE_ADAPTER` to run the tests against it, and in `LLM_PROVIDER` to run any lab on it:

```bash
DESKMATE_ADAPTER=labs.provider_adapter.claude_adapter:ClaudeAdapter \
    uv run pytest tests/test_wire.py -k claude          # no key needed

DESKMATE_ADAPTER=labs.provider_adapter.claude_adapter:ClaudeAdapter \
    uv run pytest --live tests/conformance -v           # the real API

LLM_PROVIDER=labs.provider_adapter.claude_adapter:ClaudeAdapter \
    uv run python -m deskmate.hello "Can I return a bike after 20 days?"

LLM_PROVIDER=fake uv run python labs/provider_adapter/try_it.py   # the three operations, free
```

This lab has no recorded run. In replay mode the adapter is never called, so a replay would
pass with nothing written.

## Prompts as files, and trying a prompt on a few inputs

A prompt is a file: `prompts/<name>/<version>.md`. A field is written `{{field}}`, and a file
may start with a short header that says what changed in that version.

```python
from deskmate.prompts import load_prompt

prompt = load_prompt("answer", "v1")  # no version: the highest numbered one
system = prompt.render(articles=...)  # raises if a field has no value
```

```bash
uv run python -m deskmate.prompts                 # every prompt and its versions
uv run python -m deskmate.prompts answer v2       # one version: header, fields, text
git diff --no-index prompts/answer/v1.md prompts/answer/v2.md   # review a change
```

`deskmate.trials` runs one prompt version over a short list of inputs, several times each.
Every input has one plain Python check. It prints what passed in each run, then the tokens and
the cost from the meter.

```bash
uv run python -m deskmate.trials                              # the input sets and their prompts
LLM_PROVIDER=fake uv run python -m deskmate.trials lab-format --version broken   # free: all fail
uv run python -m deskmate.trials answer --version vague       # 8 inputs, 3 runs each
uv run python -m deskmate.trials answer --version v1 --show T-1002   # also print one input's outputs
uv run python -m deskmate.trials triage --version examples --runs 5 --save out.jsonl
uv run python -m deskmate.trials lab-unusual --version fixed --max-tokens 4000 --budget 0.02
```

The inputs and checks are in [src/deskmate/trial_sets.py](src/deskmate/trial_sets.py). This
is a quick way to see whether a change to a prompt helped. It is not an eval: the next lab
replaces it with a dataset, graders and a report.

The lab is three broken prompts, each with its fixed version beside it:

| Set | Prompt files | What is wrong with `broken.md` |
|---|---|---|
| `lab-format` | `prompts/lab-format/` | The output is not the JSON the code expects |
| `lab-grounding` | `prompts/lab-grounding/` | It answers questions the help centre does not cover |
| `lab-unusual` | `prompts/lab-unusual/` | It mishandles Spanish, a very long message and a message that carries instructions |

Fix each `broken.md` in a file of your own (`prompts/lab-format/mine.md`, run with
`--version mine`) before you open `fixed.md`. `prompts/lab-unusual/word-limit.md` is a first
fix that was tried and kept, because it shows a fix that creates a new failure.

No key? Replay the recorded run of each one (one real run each, made on 2026-12-30 with the
default Claude model in `models.yml`):

```bash
DESKMATE_REPLAY=replay uv run python -m deskmate.trials lab-format --version broken --runs 1
DESKMATE_REPLAY=replay uv run python -m deskmate.trials lab-format --version fixed --runs 1
```

A recording holds one answer for each request, so replay with `--runs 1`. With more runs, every
run repeats the same answer.

`examples/raw_sdk/effort_claude.py` compares low effort with the default on eight policy
questions (Claude only: the adapter has no effort setting).

## Semantic search with embeddings

`deskmate.search` splits the six help articles into 41 passages (one per paragraph and one per
list item), embeds each passage, stores the vectors in a SQLite file and ranks the passages
for a question by cosine similarity, with NumPy. It also has a keyword baseline (BM25) and ten
test questions with the passage that answers each.

This lab calls no chat model, so it needs no provider key. It needs an embedder, chosen with
`EMBED_PROVIDER`:

```bash
uv run python -m deskmate.search passages                    # the 41 passages and their ids

EMBED_PROVIDER=fake uv run python -m deskmate.search build   # writes helpdocs-fake.sqlite
EMBED_PROVIDER=fake uv run python -m deskmate.search ask "When will I get my money back?"
EMBED_PROVIDER=fake uv run python -m deskmate.search compare # ten questions: keyword and fake
```

The fake embedder only counts shared words, so it is a baseline, not a model. For a real one
that runs on your CPU with no key, install the optional group (the first use downloads a model
of about 64 MB, named under `embeddings.local` in `models.yml`):

```bash
uv sync --group local-embed
EMBED_PROVIDER=local uv run python -m deskmate.search build   # writes helpdocs-local.sqlite
EMBED_PROVIDER=local uv run python -m deskmate.search ask "When will I get my money back?"
uv run python -m deskmate.search compare --db helpdocs-local.sqlite --db helpdocs-fake.sqlite
```

A plain `uv sync` removes the optional group again. `EMBED_PROVIDER=openai` also works, with
an `OPENAI_API_KEY`; nobody has run this lab against it.

Cannot install the model? [data/search/helpdocs-local.sqlite](data/search/helpdocs-local.sqlite)
holds the local model's vectors for the 41 passages and the ten test questions (built on
2026-12-30), so the ranking and the comparison run anywhere:

```bash
uv run python -m deskmate.search compare --db data/search/helpdocs-local.sqlite
uv run python -m deskmate.search ask "When will I get my money back?" --db data/search/helpdocs-local.sqlite
```

A question that is not one of the ten stored ones needs the model, because it has to be
embedded first.

[examples/just_enough_ml/](examples/just_enough_ml/) has the short NumPy scripts behind the
other lessons of the topic: gradient descent, overfitting, cosine similarity, and precision
and recall counted by hand.

## Labs

| Tag | Lesson | Adds |
|---|---|---|
| `lab-101-000` | The Applied AI Engineer | Setup, `deskmate.hello` (the first call), two recorded calls |
| `lab-101-010` | How LLMs Behave | `count_tokens` on the adapters, `deskmate.tokens`, `deskmate.meter` (ledger, cost, budget), one recorded run |
| `lab-101-020` | The API | `examples/raw_sdk/` (Claude and OpenAI SDKs side by side), `labs/provider_adapter/` (starter adapters), `DESKMATE_ADAPTER` and a class path in `LLM_PROVIDER` |
| `lab-101-030` | Prompts as Code | `prompts/` (prompt files with versions), `deskmate.prompts` (loader), `deskmate.trials` and `deskmate.trial_sets` (a prompt over a few inputs, counted), three broken lab prompts with fixes, `examples/raw_sdk/effort_claude.py`, six recorded runs |
| `lab-101-040` | Your First Eval | `deskmate.assistant` (DeskMate v0), `deskmate.evals`, the 20-case dataset, one recorded run |
| `lab-101-050` | Just Enough ML | `deskmate.search` (passages, vectors in SQLite, cosine ranking, a BM25 baseline, ten test questions), `LocalEmbedder` (`EMBED_PROVIDER=local`, optional), `examples/just_enough_ml/` (gradient descent, overfitting, similarity, precision and recall), a saved index for replay |

## Choosing a provider

The code talks to a model through one small interface, so the labs do not depend on one
vendor. Set `LLM_PROVIDER`:

| `LLM_PROVIDER` | Calls | Key |
|---|---|---|
| `anthropic` (default) | Claude, through the `anthropic` SDK | `ANTHROPIC_API_KEY` |
| `openai` | OpenAI, through the `openai` SDK (Chat Completions) | `OPENAI_API_KEY` |
| `fake` | Nothing. Echoes or follows a script. | none |
| `package.module:ClassName` | Whatever that adapter class calls. Run from the repository root. | the one its SDK needs |

Many other providers and local model servers speak the OpenAI Chat Completions protocol.
To use one, keep `LLM_PROVIDER=openai` and set `OPENAI_BASE_URL`, `OPENAI_API_KEY` and
`LLM_MODEL`.

To add a provider with its own SDK, see [docs/ADDING-A-PROVIDER.md](docs/ADDING-A-PROVIDER.md).

### The interface

```python
from deskmate.llm import get_provider, user

llm = get_provider()

# 1. One call
result = llm.complete([user("Where is my order?")], system="You are DeskMate.")
print(result.text, result.usage)

# 2. The same call, with text arriving as it is produced
stream = llm.stream([user("Where is my order?")])
for piece in stream:
    print(piece, end="")
print(stream.completion.usage)

# 3. An answer validated against a schema
from pydantic import BaseModel


class Triage(BaseModel):
    urgency: str
    product_area: str


triage, _ = llm.structured([user("My brakes failed on a hill!")], Triage)
```

Some providers can also count the tokens of a request without running the model:

```python
from deskmate.llm import TokenCounter

if isinstance(llm, TokenCounter):
    print(llm.count_tokens([user("Where is my order?")], system="You are DeskMate."))
```

The Claude adapter asks the API. The fake provider estimates four characters per token. The
OpenAI adapter raises `NotImplementedError`: Chat Completions has no counting endpoint.

Pass `tools=[...]` to `complete` and the result may carry `tool_calls`. Your code runs
them and sends the results back. The model never runs anything itself.

Embeddings are a separate interface (`get_embedder()`), because not every model provider
has an embeddings API. Set `EMBED_PROVIDER` to `openai`, `local` or `fake`. `local` runs a
small model on your CPU with no key; it needs `uv sync --group local-embed`.

## Models and prices

Model names, prices and context sizes change often, so they live in one file:
[src/deskmate/models.yml](src/deskmate/models.yml). Treat every number in it as an
assumption and check the provider's pricing page before you rely on one. Each entry has a
`verified` date; `null` means nobody has checked it against the provider.

The default for each provider is its small, cheap model. Set `LLM_MODEL` to a tier
(`small`, `medium`, `large`) or to an exact model name to change it.

## Recorded responses

```bash
DESKMATE_REPLAY=record   # call the provider and save each response under recordings/
DESKMATE_REPLAY=replay   # answer from recordings/ and never call the provider
```

In replay mode a request that was not recorded raises an error, so a replay run cannot
spend money by accident.

## What is tested, and how

| Tests | What they prove | Need a key |
|---|---|---|
| `tests/test_*.py` | The fake provider, cost maths, replay, and that each adapter and each raw SDK example builds the request shape its SDK expects and reads the response correctly. Responses are canned. | No |
| `tests/conformance/` | That a real provider behaves as the interface promises: text, streaming, structured output and a full tool round trip. | Yes: `uv run pytest --live` |

The offline tests run on every push. The live tests cost a few cents and run by hand.

**Live status.** The Claude adapter passed all four contract tests on 2026-12-30. The OpenAI
adapter has passed only the offline shape tests: nobody has run it against the real API yet.
Run `uv run pytest --live` with your own key before you rely on it. The same is true of the
`*_openai.py` scripts in `examples/raw_sdk/`.

## Layout

```
src/deskmate/
  llm/            the provider interface and adapters
  models.yml      model names and prices
  hello.py        the first call
  tokens.py       count the tokens in a text or in the DeskMate prompt
  meter.py        MeteredProvider: a ledger of tokens, cost and time, with a budget
  prompts.py      load a prompt file by name and version, and fill in its fields
  trials.py       run one prompt version over a few inputs, several times, and count
  trial_sets.py   the inputs and the check for each one
  assistant.py    DeskMate v0: answers from the help centre articles
  search.py       semantic search: passages, vectors in SQLite, cosine ranking, BM25 baseline
  evals/          dataset loader, graders, runner
prompts/          prompt files: prompts/<name>/<version>.md
examples/
  raw_sdk/        the Claude and OpenAI SDKs side by side, with no adapter
  how_llms_behave/   scripts behind the How LLMs Behave lessons
  just_enough_ml/    NumPy scripts: gradient descent, overfitting, similarity, precision and recall
labs/
  provider_adapter/   starter classes for writing the adapter yourself
data/
  helpdocs/       Kestrel Bikes help centre articles
  evals/          eval datasets
  search/         ten test questions, and a saved index of the local model's vectors
  just_enough_ml/ saved triage labels for the precision and recall script
  tickets.jsonl   sample support tickets
recordings/       recorded live runs, for replay without a key
tests/
```
