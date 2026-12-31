"""Cosine similarity by hand, on vectors small enough to check on paper.

uv run python examples/just_enough_ml/cosine_by_hand.py

Cosine similarity compares the directions of two vectors and ignores their lengths:
    cosine(a, b) = (a . b) / (length of a * length of b)
1 means the same direction, 0 means nothing in common, -1 means opposite.
"""

import numpy as np

pairs = [
    ("the same direction, twice as long", [3, 4], [6, 8]),
    ("a small angle apart", [3, 4], [4, 3]),
    ("at a right angle", [3, 4], [-4, 3]),
    ("opposite", [3, 4], [-3, -4]),
]

for label, a, b in pairs:
    a, b = np.array(a), np.array(b)
    dot = a @ b  # multiply matching numbers, then add: 3*6 + 4*8
    lengths = np.linalg.norm(a) * np.linalg.norm(b)  # length of [3, 4] is 5
    print(f"{label}")
    print(f"  a = {a.tolist()}, b = {b.tolist()}")
    print(
        f"  dot product {dot}, lengths {np.linalg.norm(a):g} * {np.linalg.norm(b):g} = {lengths:g}"
    )
    print(f"  cosine = {dot} / {lengths:g} = {dot / lengths:.2f}")
    print()
