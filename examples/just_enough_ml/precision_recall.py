"""Precision, recall and F1, counted by hand from saved predictions.

uv run python examples/just_enough_ml/precision_recall.py                  # real model output
uv run python examples/just_enough_ml/precision_recall.py --illustrative   # made-up numbers
uv run python examples/just_enough_ml/precision_recall.py --label safety

The real file holds 36 predictions from one saved run of the triage prompt (12 tickets,
3 runs each). The illustrative file was written by hand to show both kinds of error.
"""

import argparse
import json
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "data" / "just_enough_ml"

parser = argparse.ArgumentParser()
parser.add_argument("--illustrative", action="store_true", help="use the hand-written set")
parser.add_argument("--label", default="urgent", help="the class to measure")
args = parser.parse_args()

name = "illustrative-labels.json" if args.illustrative else "triage-rules-labels.json"
data = json.loads((DATA / name).read_text(encoding="utf-8"))
rows, labels, label = data["predictions"], data["labels"], args.label

print(f"file  data/just_enough_ml/{name}")
print(f"      {'REAL model output' if data['real'] else 'ILLUSTRATIVE: written by hand'}")
print(f"      {len(rows)} predictions")
print()

# The confusion table: one row per expected label, one column per predicted label.
print("confusion table (rows: expected, columns: predicted)")
print(f"{'':<10}" + "".join(f"{p:>9}" for p in labels) + f"{'total':>9}")
for expected in labels:
    counts = [
        sum(1 for r in rows if r["expected"] == expected and r["predicted"] == predicted)
        for predicted in labels
    ]
    print(f"{expected:<10}" + "".join(f"{c:>9}" for c in counts) + f"{sum(counts):>9}")
print()

correct = sum(1 for r in rows if r["expected"] == r["predicted"])
print(f"accuracy  {correct}/{len(rows)} = {correct / len(rows):.2f}   (all labels together)")
print()

# One class at a time. Every prediction falls into exactly one of four groups.
tp = sum(1 for r in rows if r["predicted"] == label and r["expected"] == label)
fp = sum(1 for r in rows if r["predicted"] == label and r["expected"] != label)
fn = sum(1 for r in rows if r["predicted"] != label and r["expected"] == label)
tn = len(rows) - tp - fp - fn

print(f'for the class "{label}":')
print(f"  true positives   {tp:>2}   said {label}, and it was")
print(f"  false positives  {fp:>2}   said {label}, and it was not")
print(f"  false negatives  {fn:>2}   it was {label}, and the model said something else")
print(f"  true negatives   {tn:>2}   not {label}, and the model did not say {label}")
print()

precision = tp / (tp + fp) if tp + fp else 0.0
recall = tp / (tp + fn) if tp + fn else 0.0
f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

print(f"  precision  {tp}/{tp + fp} = {precision:.2f}   of those it called {label}, how many were")
print(f"  recall     {tp}/{tp + fn} = {recall:.2f}   of the real {label} ones, how many it found")
print(f"  F1         {f1:.2f}          2 * precision * recall / (precision + recall)")

missed = sorted({r["ticket"] for r in rows if r["predicted"] != label and r["expected"] == label})
wrong = sorted({r["ticket"] for r in rows if r["predicted"] == label and r["expected"] != label})
print()
print(f"  missed tickets (false negatives): {', '.join(missed) or 'none'}")
print(f"  wrongly flagged (false positives): {', '.join(wrong) or 'none'}")
