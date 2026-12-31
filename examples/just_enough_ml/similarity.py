"""What embeddings capture and what they miss: similarity scores for chosen pairs.

uv run python examples/just_enough_ml/similarity.py                        # the fake embedder only
EMBED_PROVIDER=local uv run python examples/just_enough_ml/similarity.py   # a real small model too

The fake embedder only counts shared words, so it is the baseline: where the real model
scores a pair very differently from it, the model is using something other than the words.
"""

import os

from deskmate.llm import cosine, get_embedder

PAIRS = [
    ("same meaning, different words", "refund", "money back"),
    (
        "same meaning, different words",
        "My bike arrived broken.",
        "The bicycle was damaged when it was delivered.",
    ),
    (
        "same words, different meaning",
        "The charge for express shipping is $45.",
        "A full battery charge takes 4.5 hours.",
    ),
    (
        "same words, different meaning",
        "Can I return the bike?",
        "When will my bike return from the repair shop?",
    ),
    ("negation", "I can return it.", "I cannot return it."),
    ("negation", "The warranty covers brake pads.", "The warranty does not cover brake pads."),
    (
        "question and its answer",
        "How long do refunds take?",
        "Refunds go back to the original payment method within 5 to 10 business days "
        "after we receive the item.",
    ),
    (
        "question and an unrelated sentence",
        "How long do refunds take?",
        "Inflate the tyres to the pressure printed on the sidewall.",
    ),
    ("order number, two digits swapped", "KB-204817", "KB-204871"),
    ("order number, all digits different", "KB-204817", "KB-930265"),
    (
        "order number inside a sentence",
        "Where is my order KB-204817?",
        "Where is my order KB-204871?",
    ),
    ("unrelated", "Where is my order?", "The left pedal has a reverse thread."),
]

name = os.environ.get("EMBED_PROVIDER", "fake")
embedders = [get_embedder("fake")] if name == "fake" else [get_embedder(name), get_embedder("fake")]

print("cosine similarity: 1.00 means the same direction, 0.00 means nothing in common")
print()
print("".join(f"{e.name:>7}" for e in embedders) + "   pair")
for kind, first, second in PAIRS:
    scores = ""
    for embedder in embedders:
        a, b = embedder.embed([first, second])
        scores += f"{cosine(a, b):7.2f}"
    print(f"{scores}   {kind}")
    print(f"{'':<{7 * len(embedders)}}     {first!r}")
    print(f"{'':<{7 * len(embedders)}}     {second!r}")
