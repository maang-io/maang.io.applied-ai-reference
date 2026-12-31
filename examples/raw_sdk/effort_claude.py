"""How much the model reasons before it answers: the `effort` setting, with the raw SDK.

The current Claude models decide for themselves how much to think before answering. You do
not ask for "step by step" in the prompt. `output_config={"effort": ...}` moves that amount
up or down. This script asks eight policy questions that each combine two or three rules
from the help centre, at low effort and at the default, and counts the right answers, the
output tokens (thinking is billed as output) and the time.

uv run python examples/raw_sdk/effort_claude.py [RUNS]
"""

import re
import sys
import time

import anthropic

from deskmate.assistant import load_articles
from deskmate.models import resolve_model

MODEL = resolve_model("anthropic")  # the model name lives in models.yml
SYSTEM = (
    "You are DeskMate, the support assistant for Kestrel Bikes, an online bike shop. "
    "Answer from the help centre articles only.\n\n"
    "End your reply with one line in this form:\n"
    "ANSWER: <a dollar amount as a plain number, or yes, or no, or not available>\n\n"
    f"<articles>\n{load_articles()}\n</articles>"
)

# Each question needs more than one rule from the articles. The second item is the answer.
QUESTIONS = [
    (
        "I bought a $900 bike and a $60 helmet in one order. Both arrived in perfect condition "
        "and are unused. I am returning both. How much is taken from my refund for the return "
        "labels in total?",
        "43",
    ),
    (
        "My order is a $140 wheel and a $20 bottle, with standard shipping. "
        "What does the shipping cost?",
        "0",
    ),
    (
        "My order is one $120 pair of tyres and I want it in 2 business days. "
        "What is the total with shipping?",
        "138",
    ),
    (
        "My e-bike battery is 20 months old and has been through 510 charge cycles. "
        "Is it still under warranty?",
        "no",
    ),
    (
        "A local shop charged me $90 to assemble my bike. I sent you the receipt 40 days after "
        "delivery. How much will you refund?",
        "0",
    ),
    (
        "My $800 bike arrived with a cracked frame and I am returning it 10 days after "
        "delivery. How much is taken from my refund for the return label?",
        "0",
    ),
    (
        "I am ordering a $2,400 e-bike and I need it in 2 business days. "
        "What will express shipping cost me?",
        "not available",
    ),
    (
        "I bought my Kestrel bike second-hand from the first owner a year ago. The fork has a "
        "manufacturing defect. Is it covered by the warranty?",
        "no",
    ),
]

_ANSWER = re.compile(r"^ANSWER:\s*(.+?)\s*$", re.MULTILINE | re.IGNORECASE)


def final_answer(text: str) -> str:
    """The value on the last ANSWER line, as a bare number or phrase."""
    found = _ANSWER.findall(text)
    if not found:
        return ""
    value = found[-1].lower().strip(" .*`").replace("$", "").replace(",", "")
    return re.sub(r"\.00$", "", value)


def ask(client, question: str, effort: str | None):
    """One call. Returns (final answer, output tokens, seconds, whether a thinking block came)."""
    extra = {"output_config": {"effort": effort}} if effort else {}  # None: the model's default
    started = time.perf_counter()
    response = client.messages.create(
        model=MODEL,
        max_tokens=4000,
        system=SYSTEM,
        messages=[{"role": "user", "content": question}],
        **extra,
    )
    seconds = time.perf_counter() - started
    text = "".join(block.text for block in response.content if block.type == "text")
    thought = any(block.type == "thinking" for block in response.content)
    return final_answer(text), response.usage.output_tokens, seconds, thought


def main(client=None, runs: int = 3):
    client = client or anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
    n = len(QUESTIONS)
    print(f"{'effort':<8} {'run':>3} {'right':>6} {'out tokens':>11} {'seconds':>8} {'thought':>8}")
    for effort in ("low", None):
        totals = [0, 0, 0.0]
        for run in range(1, runs + 1):
            right = tokens = thought = 0
            seconds = 0.0
            wrong = []
            for number, (question, expected) in enumerate(QUESTIONS, 1):
                answer, out, took, did_think = ask(client, question, effort)
                tokens += out
                seconds += took
                thought += did_think
                if answer == expected:
                    right += 1
                else:
                    wrong.append(
                        f"q{number}: {answer or 'no ANSWER line'!r}, expected {expected!r}"
                    )
            name = effort or "default"
            print(
                f"{name:<8} {run:>3} {f'{right}/{n}':>6} {tokens:>11} {seconds:>8.1f} "
                f"{f'{thought}/{n}':>8}"
            )
            for line in wrong:
                print(f"{'':<13}{line}")
            totals = [totals[0] + right, totals[1] + tokens, totals[2] + seconds]
        print(
            f"{name:<8} {'all':>3} {f'{totals[0]}/{n * runs}':>6} {totals[1]:>11} "
            f"{totals[2]:>8.1f}\n"
        )


if __name__ == "__main__":
    main(runs=int(sys.argv[1]) if len(sys.argv) > 1 else 3)
