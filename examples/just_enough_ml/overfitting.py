"""Fit curves of growing flexibility to 15 noisy points, and test on points held back.

uv run python examples/just_enough_ml/overfitting.py

A polynomial of degree d has d + 1 adjustable numbers. Degree 1 is a straight line.
A higher degree can bend more, so it can follow the training points more closely.
The question is whether it also does better on points it has never seen.
"""

import numpy as np
from numpy.polynomial import Polynomial

rng = np.random.default_rng(0)  # a fixed seed: the same points on every run

# 15 points from one simple curve (one wave of a sine), with noise added.
x = np.linspace(0, 1, 15)
y = np.sin(2 * np.pi * x) + rng.normal(0, 0.2, size=15)

# Hold back 5 points. The model never sees them during fitting.
test = np.array([1, 4, 7, 10, 13])
train = np.array([i for i in range(15) if i not in test])


def error(model: Polynomial, rows: np.ndarray) -> float:
    """Mean squared error of the model on the chosen points."""
    return float(np.mean((model(x[rows]) - y[rows]) ** 2))


print(f"{len(train)} training points, {len(test)} test points")
print()
print("degree  parameters  train error  test error")
for degree in range(1, 10):
    model = Polynomial.fit(x[train], y[train], degree)  # least squares on the training points
    print(f"{degree:6d}  {degree + 1:10d}  {error(model, train):11.4f}  {error(model, test):10.4f}")
