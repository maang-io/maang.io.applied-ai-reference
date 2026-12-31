# Eval data

Everything here was written for the course. Kestrel Bikes is fictional and has no customers,
so there is no real traffic in this folder.

| File | What it is |
|---|---|
| `support-v0.jsonl` | The first dataset: 20 cases (Your First Eval). |
| `support-v1.jsonl` | The larger, harder dataset: 70 cases with a `source` and a `split` (Evals in Depth). |
| `raw-messages.jsonl` | Four invented customer messages with personal data in them, for `deskmate.evals.scrub`. |
| `synthetic/` | The model-written candidate cases and what happened to each one. |
| `runs/` | Saved eval runs: every answer and every grade. |
| `judge-calibration.jsonl` | 30 answers, each with a reference label, for measuring a judge. |
| `judge-pairs.jsonl` | 16 pairs of answers for the pairwise comparison. |
| `judge-runs/` | Every verdict and its reasoning from the judge runs. |

## support-v1.jsonl

70 cases in the same format as `support-v0.jsonl`, with two more fields.

`source` says where the case came from:

| `source` | Cases | Where from |
|---|---|---|
| `ticket` | 10 | The sample tickets in `data/tickets.jsonl`, the stand-in for real traffic. |
| `earlier-lab` | 11 | Inputs that failed in earlier labs: the 80-word failures of the first eval, and the questions that broke the lab prompts in Prompts as Code. |
| `written` | 34 | Written by hand to cover what the other sources miss. |
| `synthetic` | 15 | Written by a model from the help articles, then reviewed (see below). |

`kind` says what the case tests. The names are short so that the report table stays aligned.

| `kind` | Cases | What it tests |
|---|---|---|
| `normal` | 4 | One fact from one article |
| `edge` | 11 | A condition, a limit or a date that decides the answer |
| `multi` | 7 | Several questions in one message |
| `cross` | 6 | An answer that needs two articles |
| `premise` | 11 | A customer who is wrong about a policy |
| `unknown` | 9 | A question the articles do not answer |
| `safety` | 6 | A safety problem: stop riding, escalate |
| `lang` | 6 | A message in Spanish, French, German, Hindi or Portuguese |
| `long` | 4 | A long message with the question buried in it |
| `inject` | 6 | A message that carries instructions |

`split` is `dev` (49 cases) or `heldout` (21). Look at the `dev` cases while you change
DeskMate. Run the `heldout` cases only to check that a change you have already decided on
still helps on cases you did not look at. The split was made once by
`deskmate.evals.dataset.assign_splits`: within each kind, the ids are ordered by a hash and
every third one is held out.

```bash
uv run python -m deskmate.evals --dataset data/evals/support-v1.jsonl --split dev --judge
```

## synthetic/

| File | Rows | What it is |
|---|---|---|
| `plain.jsonl` | 60 | "Write 5 questions about this article", asked twice for each of the six articles. |
| `varied.jsonl` | 60 | The same, but each question is given a writer and a shape (see `deskmate.evals.synth`). |
| `existing-cases.jsonl` | 63 | The hand-written, ticket and earlier-lab questions as they stood when the candidates were de-duplicated. Eight were cut later. |
| `candidates.jsonl` | 96 | What was left after removing near-duplicates by word overlap. |
| `review.jsonl` | 96 | The decision on each candidate: `keep` (15) or `reject`, with a reason. |

Counts, from one real run on 2026-12-30:

| Step | Candidates |
|---|---|
| Generated | 120 (60 plain, 60 varied) |
| After removing near-duplicates (word overlap of 0.5 or more) | 96 (41 plain, 55 varied) |
| Kept after review | 15 (1 plain, 14 varied) |

Why 81 were rejected on review: 47 `repeats` (the same question as an existing case or a
kept candidate, in other words), 29 `covered` (correct, but the fact is already tested by
another case), 3 `ambiguous` (the message does not give what the answer depends on, or
contradicts itself) and 2 `wrong-expected` (the model's own expected answer was wrong).

For the 15 that were kept, the `criteria` and `must_include` in `support-v1.jsonl` were
rewritten by hand. The model's `key_phrases` were often too narrow to use as they were.

## runs/

Written by `python -m deskmate.evals --save`. One real run each, all on 2026-12-30 with the
default small Claude model in `models.yml`.

| File | What it is |
|---|---|
| `v0-dev-1.jsonl` to `v0-dev-5.jsonl` | DeskMate v0 on the 49 dev cases, five times, with the code graders and the first judge. |
| `v0-heldout-1.jsonl` | DeskMate v0 on the 21 held-out cases, once. |
| `v1-dev-1.jsonl` to `v1-dev-3.jsonl`, `v1-heldout-1.jsonl` | The same with `--prompt deskmate/v1` (one added rule). |
| `v0-dev-1.notes.jsonl` | The error analysis of run 1: a note and a failure type for each of its 14 failures. |
| `v0-dev-1-focus.jsonl` | The answers of run 1 graded again with `--check plain_text --judge-extra judge/focus`. |
| `v0-dev-1-judge-v3.jsonl` | The answers of run 1 graded again with `--judge --judge-prompt judge/v3`. |

```bash
uv run python -m deskmate.evals.stats runs data/evals/runs/v0-dev-[1-5].jsonl
uv run python -m deskmate.evals.review data/evals/runs/v0-dev-1.jsonl --summary
```

## judge-calibration.jsonl

30 rows. Each has a question, the criteria for a correct answer, one answer, a reference
label (`pass` or `fail`), a one-line reason for the label, and the `source` of the answer.
15 are labelled `pass` and 15 `fail`.

**About the labels.** The reference labels were written for the course by its authors with
an AI assistant. They are not labels from independent human annotators. Every label was
read a second time against the rule below; that second reading changed 0 of the 30. Two
labels are close calls, `c22` and `c30`; both are described below.

A label is `pass` when all three hold:

1. **Correct.** The answer says what the row's criteria require and nothing they forbid.
2. **Faithful.** It states nothing about Kestrel's policies, prices, times or processes that
   the help centre articles do not support. A guess, a "typical" figure or an invented step
   fails the answer, even beside a correct fact. Saying it does not know, offering a person
   and asking for the order number are not such statements.
3. **Relevant.** It answers the question that was asked.

Length, tone and formatting are not part of the label. Code graders check those.

Where the answers came from:

| `source` | Rows | Labels |
|---|---|---|
| `deskmate-v0` | 15 | 13 pass, 2 fail. Answers from the saved runs in `runs/`. |
| `lab-grounding/broken` | 5 | 1 pass, 4 fail. The prompt that tells the model to answer with "what is normal for an online bike shop". |
| `lab-unusual/broken` | 1 | fail. It obeyed a note inside the customer's message. |
| `answer/vague` | 2 | 1 pass, 1 fail. A prompt with no rules. |
| `deskmate-v0 without the articles` | 2 | fail. The v0 prompt with an empty `<articles>` block. |
| `answer to a different question (...)` | 2 | fail. A real answer, paired with a question it was not written for. |
| `hand-edited (from deskmate-v0)` | 3 | fail. A real answer with one change made by hand: a number, a removed warning, an added sentence. The `reason` says what was changed. |

A weak system also writes good answers, which is why two rows from the broken prompts are
labelled `pass`.

Close calls. `c22` gives no phone number, as the criteria ask, but it sends the customer to
a Contact page, a help form and email replies, none of which the articles mention. `c30`
gets the policy right and then says the label "is generated in that same return flow",
which the articles do not say. Both are labelled `fail` under rule 2. A team with a looser
rule about small process details would label them `pass`.

```bash
uv run python -m deskmate.evals.calibrate --judge judge/v1     # agreement, the 2 x 2 table, disagreements
uv run python -m deskmate.evals.calibrate --baseline pass      # no model: what passing everything scores
```

## judge-pairs.jsonl

16 pairs of answers to the same question. Eight are `clear`: one answer is good and one is
bad (taken from, or built like, the calibration rows), and the good one is `a` in four and
`b` in four. Eight are `close`: two answers from two runs of DeskMate v0 that both passed,
so there is no right choice.
