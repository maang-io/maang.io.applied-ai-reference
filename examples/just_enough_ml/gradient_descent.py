"""Fit a straight line to 20 noisy points by gradient descent, with plain NumPy.

uv run python examples/just_enough_ml/gradient_descent.py

The model is  y = w * x + b.  It has two adjustable numbers (parameters): w and b.
Training means: start with both at zero, measure how wrong the line is (the loss),
and move w and b a small step in the direction that makes the loss smaller. Repeat.
"""

import numpy as np

rng = np.random.default_rng(0)  # a fixed seed: the same "random" points on every run

# The data: 20 points near the line y = 2x + 1. The noise stands for measurement error.
x = np.linspace(0, 5, 20)
y = 2 * x + 1 + rng.normal(0, 0.5, size=20)


def loss(w: float, b: float) -> float:
    """Mean squared error: the average of (prediction - truth) squared."""
    return float(np.mean((w * x + b - y) ** 2))


def gradient(w: float, b: float) -> tuple[float, float]:
    """How fast the loss grows when w grows, and when b grows (its two slopes)."""
    error = w * x + b - y
    return float(np.mean(2 * error * x)), float(np.mean(2 * error))


def train(learning_rate: float, steps: int, show_every: int) -> None:
    w, b = 0.0, 0.0
    print(f"learning rate {learning_rate:f}".rstrip("0"))
    print("  step         w         b            loss")
    for step in range(steps + 1):
        if step % show_every == 0:
            print(f"  {step:4d}  {w:8.3f}  {b:8.3f}  {loss(w, b):14.4f}")
        dw, db = gradient(w, b)
        w -= learning_rate * dw  # step downhill: against the slope
        b -= learning_rate * db
    print()


best_w, best_b = np.polyfit(x, y, 1)  # the exact least-squares answer, for comparison
print("the points were made from  y = 2x + 1  plus noise")
print(f"best possible line for these 20 points:  w = {best_w:.3f}, b = {best_b:.3f}")
print(f"its loss: {loss(best_w, best_b):.4f}  (not zero: the noise cannot be fitted by a line)")
print()

train(learning_rate=0.05, steps=500, show_every=50)  # a good size: gets to the answer
train(learning_rate=0.00005, steps=500, show_every=100)  # too small: barely moves
train(learning_rate=0.15, steps=10, show_every=1)  # too large: every step overshoots
