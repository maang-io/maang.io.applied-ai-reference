"""Turn text into a vector, and see how that differs from a hash.

uv run python examples/just_enough_ml/embed_text.py                        # the fake embedder
EMBED_PROVIDER=local uv run python examples/just_enough_ml/embed_text.py   # a real small model

The local model needs the optional library:  uv sync --group local-embed
"""

import hashlib
import os

from deskmate.llm import cosine, get_embedder

embedder = get_embedder(os.environ.get("EMBED_PROVIDER", "fake"))
texts = ["refund", "refunds", "money back", "battery"]
vectors = embedder.embed(texts)

print(f"embedder: {embedder.name}")
print(f"each text becomes a list of {len(vectors[0])} numbers. The first 6 of each:")
for text, vector in zip(texts, vectors, strict=True):
    print(f"  {text:<12}" + "  ".join(f"{number:7.3f}" for number in vector[:6]) + "  ...")
print()

print('a hash and an embedding, each compared with "refund":')
print(f"  {'text':<12}{'sha256 (first 12 hex digits)':<30}{'hex digits equal':<18}cosine")
base_hash = hashlib.sha256(texts[0].encode()).hexdigest()
for text, vector in zip(texts, vectors, strict=True):
    digest = hashlib.sha256(text.encode()).hexdigest()
    same = sum(1 for a, b in zip(base_hash, digest, strict=True) if a == b)
    print(f"  {text:<12}{digest[:12]:<30}{f'{same} of 64':<18}{cosine(vectors[0], vector):.3f}")
