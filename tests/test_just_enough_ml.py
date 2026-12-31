"""The scripts under examples/just_enough_ml/ run offline and print what the lessons quote."""

import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "examples" / "just_enough_ml"


def run(script: str, *args: str, env: dict | None = None) -> str:
    import os

    full_env = {k: v for k, v in os.environ.items() if k != "EMBED_PROVIDER"} | (env or {})
    done = subprocess.run(
        [sys.executable, str(SCRIPTS / script), *args],
        capture_output=True,
        text=True,
        env=full_env,
    )
    assert done.returncode == 0, done.stderr
    return done.stdout


def rows(output: str) -> list[list[str]]:
    return [line.split() for line in output.splitlines() if line.strip()]


def test_gradient_descent_reaches_the_least_squares_answer():
    out = run("gradient_descent.py")
    assert "w = 1.947, b = 1.040" in out
    good, small, large = out.split("learning rate ")[1:]
    assert rows(good)[-1][:3] == ["500", "1.947", "1.040"]  # the same answer, found by steps
    assert float(rows(small)[-1][3]) > 10  # too small: the loss is still high after 500 steps
    losses = [float(r[3]) for r in rows(large)[2:]]
    assert losses == sorted(losses) and losses[-1] > 1_000_000  # too large: it grows every step


def test_overfitting_shows_train_error_falling_and_test_error_rising_again():
    table = [r for r in rows(run("overfitting.py")) if r and r[0].isdigit() and len(r) == 4]
    train = [float(r[2]) for r in table]
    test = [float(r[3]) for r in table]
    assert len(table) == 9
    assert train == sorted(train, reverse=True)  # more parameters never fit the training set worse
    best = test.index(min(test)) + 1
    assert best == 5
    assert test[-1] > 10 * min(test)  # degree 9: perfect on training, far worse on the test points


def test_precision_and_recall_on_the_real_triage_run():
    out = run("precision_recall.py")
    assert "REAL model output" in out and "36 predictions" in out
    assert "accuracy  33/36 = 0.92" in out
    assert "precision  3/3 = 1.00" in out
    assert "recall     3/6 = 0.50" in out
    assert "F1         0.67" in out
    assert "missed tickets (false negatives): T-1007" in out


def test_precision_and_recall_on_the_illustrative_set():
    out = run("precision_recall.py", "--illustrative")
    assert "ILLUSTRATIVE: written by hand" in out
    assert "precision  4/7 = 0.57" in out
    assert "recall     4/6 = 0.67" in out
    assert "F1         0.62" in out


def test_the_real_labels_match_the_hand_written_expected_labels():
    import json

    from deskmate.trial_sets import TRIAGE_EXPECTED

    path = SCRIPTS.parents[1] / "data" / "just_enough_ml" / "triage-rules-labels.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert len(data["predictions"]) == 36
    assert all(r["expected"] == TRIAGE_EXPECTED[r["ticket"]] for r in data["predictions"])


def test_cosine_by_hand():
    out = run("cosine_by_hand.py")
    for line in ["= 1.00", "24 / 25 = 0.96", "0 / 25 = 0.00", "= -1.00"]:
        assert line in out


@pytest.mark.parametrize("script", ["similarity.py", "embed_text.py"])
def test_embedding_scripts_run_with_the_fake_embedder(script):
    out = run(script)
    assert "fake" in out
    if script == "similarity.py":
        assert "0.00   same meaning, different words" in out  # word hashing sees no link
        assert "'KB-204871'" in out
