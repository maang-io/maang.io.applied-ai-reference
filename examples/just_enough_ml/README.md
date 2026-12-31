# Scripts for "Just Enough ML"

Short scripts whose output the lessons of the topic "Just Enough ML" show. They use NumPy
and nothing else: no machine learning framework, no provider key, no model call. Each one
runs in about a second. Run them from the repo root:

```bash
uv run python examples/just_enough_ml/gradient_descent.py
```

| Script | Lesson | What it shows |
|---|---|---|
| `gradient_descent.py` | What Training Is | A line fitted to 20 noisy points by gradient descent: the loss falling, then a learning rate that is too small and one that is too large |
| `overfitting.py` | What Training Is | Polynomials of degree 1 to 9 fitted to 10 points and tested on 5 held back: training error keeps falling, test error rises again |
| `cosine_by_hand.py` | Embeddings and Similarity | Cosine similarity worked out on four pairs of two-number vectors |
| `embed_text.py` | Embeddings and Similarity | A text as a vector, and a hash next to an embedding for "refund", "refunds" and "money back" |
| `similarity.py` | Embeddings and Similarity | Similarity scores for twelve chosen pairs: what an embedding model captures and what it misses |
| `precision_recall.py` | The Vocabulary | A confusion table, then precision, recall and F1 counted by hand from saved predictions |

The numbers are the same on every run: the random seeds are fixed, and `precision_recall.py`
reads saved data.

## The embedding scripts

`embed_text.py` and `similarity.py` use the fake embedder unless you set `EMBED_PROVIDER`.
The fake embedder only counts shared words. To see a real model, install the optional local
one (it runs on your CPU and needs no key) and name it:

```bash
uv sync --group local-embed
EMBED_PROVIDER=local uv run python examples/just_enough_ml/similarity.py
```

The first run downloads the model named under `embeddings.local` in
[models.yml](../../src/deskmate/models.yml), about 64 MB. With the local model,
`similarity.py` prints its score and the fake embedder's score side by side.

## The data behind `precision_recall.py`

| File | What it is |
|---|---|
| `data/just_enough_ml/triage-rules-labels.json` | **Real.** 36 predictions: the `triage/rules` prompt on the 12 sample tickets, 3 runs each, made on 2026-12-30 with the default Claude model. Expected labels are `TRIAGE_EXPECTED` in `src/deskmate/trial_sets.py`. |
| `data/just_enough_ml/illustrative-labels.json` | **Made up by hand.** 20 predictions chosen so that the `urgent` class has both kinds of error. Use it with `--illustrative`. |

The real run has one kind of error only (an `urgent` ticket labelled `routine`, the same
ticket in all three runs), so its precision is 1.00. The illustrative set exists to show a
case where precision and recall are both below 1.
