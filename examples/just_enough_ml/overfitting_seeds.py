"""Repeat the overfitting experiment with 20 different sets of noisy points.

uv run python examples/just_enough_ml/overfitting_seeds.py

overfitting.py uses one fixed seed, so it shows one set of points. This script changes
only the seed, 20 times, to check that the pattern is not an accident of that one set:
some middle degree has the lowest test error, and the most flexible curve (degree 9)
does much worse on the points it has not seen.
"""

import warnings

import numpy as np
from numpy.polynomial import Polynomial

warnings.simplefilter("ignore")  # degree 9 on 10 points is badly conditioned; that is the point

x = np.linspace(0, 1, 15)
test = np.array([1, 4, 7, 10, 13])
train = np.array([i for i in range(15) if i not in test])

print("seed  best degree  its test error  degree 9 test error  degree 9 at least twice as bad")
count = 0
best_degrees = []
for seed in range(20):
    rng = np.random.default_rng(seed)
    y = np.sin(2 * np.pi * x) + rng.normal(0, 0.2, size=15)
    errors = {}
    for degree in range(1, 10):
        model = Polynomial.fit(x[train], y[train], degree)
        errors[degree] = float(np.mean((model(x[test]) - y[test]) ** 2))
    best = min(errors, key=errors.get)
    best_degrees.append(best)
    worse = best < 9 and errors[9] > 2 * errors[best]
    count += worse
    flag = "yes" if worse else "no"
    print(f"{seed:4d}  {best:11d}  {errors[best]:14.4f}  {errors[9]:19.4f}  {flag}")

print()
print(f"degree 9 at least twice as bad as the best degree: {count} of 20 seeds")
print(f"best degrees seen: {sorted(set(best_degrees))}")
