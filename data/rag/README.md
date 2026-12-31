# Data for the retrieval labs (Building RAG)

Everything here was written for the course. Kestrel Bikes is fictional.

| File | What it is |
|---|---|
| `questions.jsonl` | 48 questions over `data/helpdocs-v2/`, each with the text that answers it. |
| `faithfulness-calibration.jsonl` | 32 answers, each with the passages it cites and a reference label, for measuring the faithfulness judge. |
| `judge-runs-faithful-v1.jsonl` | Every verdict and its reasoning from three runs of the judge over those 32 answers. |
| `cache-local.sqlite` | Saved vectors and reranker scores from the two local models, so the experiments run with no model installed. |
| `runs/` | Saved runs: retrieval results and DeskMate v2's answers with every grade. |

## The labels are reference labels

The evidence for each question, the reference answers and the 32 pass/fail labels were
**written for the course by its authors with an AI assistant. They are not labels from
independent human annotators.** They were checked against the articles by a script (every
piece of evidence is a quote that exists in the article it names), and each was read again
against a written rule. On a real project, people who know the product write and check these.

## questions.jsonl

```json
{"id": "twin-01", "kind": "twin", "split": "heldout",
 "question": "How long does the Portland store hold an order I'm collecting?",
 "gold": [[{"doc": "store-portland", "evidence": "The Portland store holds a collected order for 10 days"}]],
 "answer": "10 days after the ready email.",
 "must_include": ["10 days"], "must_not_include": ["7 days", "5 days"]}
```

`gold` says what answers the question, as evidence: an article and a short quote from it. A
chunk is right when it comes from that article and contains the quote. Chunk ids change every
time the chunking changes; the quote does not, so the same labels measure every chunking.

`gold` is a list of the things the question needs. Each is a list of alternatives: any one of
them will do. `[[A]]` needs A. `[[A], [B, C]]` needs A, and either B or C.

`answer` is a reference answer for a person reading results. `must_include` and
`must_not_include` are the phrases the `correct` grader looks for (`a|b` means either).

| `kind` | Questions | What it tests |
|---|---|---|
| `shared` | 8 | The question uses the article's own words. |
| `paraphrase` | 8 | The question says it in other words. |
| `exact` | 8 | The question turns on an identifier: a part number, an error code, a serial number. |
| `twin` | 6 | The answer is in one of several nearly identical articles. |
| `newer` | 5 | Two articles disagree and the newer one is right. |
| `multi` | 7 | The answer needs two passages, usually from two articles. |
| `none` | 6 | The help centre does not answer it. `gold` is empty; the right reply is to decline. |

`split` is `dev` (35 questions, 31 with an answer) or `heldout` (13 questions, 11 with an
answer). It was made once with `deskmate.evals.dataset.assign_splits`: within each kind the
ids are ordered by a hash and every third one is held out. Change the pipeline while looking
at `dev`. Run `heldout` only to check a change you have already decided on. With 11
answerable questions, one question is 9 points: read the held-out numbers as a check, not
as a measurement.

## faithfulness-calibration.jsonl

32 answers: 17 labelled `pass` (faithful) and 15 labelled `fail`. All 32 were written by hand
(`"source": "written"`), in the style of DeskMate's answers. The 15 unfaithful ones each break
the rule in one known way: a changed number, a fact from general bike knowledge, an invented
policy detail, a value from the older article, the wrong row of a table, or a true fact that
is in the help centre but not in the passage the answer cites.

The rule: an answer is faithful when every statement it makes about Kestrel is supported by
the passages it cites. Four rows are close calls under that rule and are worth reading:
`f22`, `f26` and `f30` state something true that their cited passage does not contain, and
`f15` applies a rule about "parts" to a helmet.

Each row carries the text of its passages, copied from the `titled-100` chunks. A test checks
that they still match the chunker.

This set was written by the same authors as the judge prompt, and nobody else labelled it. A
judge that agrees with it has been shown to apply this rule to these 32 answers. It has not
been shown to agree with your users.

## cache-local.sqlite

Two tables: `vectors` (a hash of the model name and the text, then the vector as 32-bit
floats) and `scores` (a hash of the model name, the question and the passage, then the
reranker's score). Built on 2026-12-30 with the models named under `embeddings.local` and
`rerankers.local` in `models.yml`.

It holds the vector of every chunk of the twelve chunkings in the grid and of the 48
questions, and the reranker's scores for the first 20 chunks of the hybrid search on
`titled-100` and `fixed-50`. With `EMBED_PROVIDER=local`, a text that is in the file never
reaches the model, so `grid`, `stages`, `retrieval` and the replays run without the optional
install. A new question, or a changed article, needs the model.

To build it again after changing an article or a chunker (needs `uv sync --group local-embed`):

```bash
rm data/rag/cache-local.sqlite
for split in dev heldout; do
  EMBED_PROVIDER=local uv run python -m deskmate.rag --fill-cache grid --split $split
  EMBED_PROVIDER=local uv run python -m deskmate.rag --fill-cache stages --split $split
  EMBED_PROVIDER=local uv run python -m deskmate.rag --fill-cache stages --split $split --chunking fixed-50
  for config in start chunks grounded final; do
    EMBED_PROVIDER=local LLM_PROVIDER=fake uv run python -m deskmate.rag --fill-cache lab --config $config --split $split
  done
done
```

## runs/

| Files | What |
|---|---|
| `retrieval-{start,chunks,final}-{dev,heldout}.jsonl` | One row per question: the rank of what it needs, recall@1, recall@5. No model call. |
| `{start,grounded,final,stuffed}-dev-{1,2,3}.jsonl` | Three runs of each configuration on the dev questions: the answer, its citations, what was retrieved, every grade, tokens and cost. |
| `start-heldout-{1,2,3}.jsonl`, `final-heldout-{1,2}.jsonl` | The same on the held-out questions. The third `final` run and the `stuffed` runs on held-out were not made: the account ran out of credit first. |

The configurations are in `deskmate.rag.lab.CONFIGS`. All runs were made on 2026-12-30 with
the default Claude model in `models.yml`. Read them with:

```bash
uv run python -m deskmate.rag summary data/rag/runs/final-dev-[1-3].jsonl
uv run python -m deskmate.rag compare --metric faithful --a data/rag/runs/start-dev-[1-3].jsonl \
                                                        --b data/rag/runs/grounded-dev-[1-3].jsonl
```
