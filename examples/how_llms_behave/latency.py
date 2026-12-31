"""Time to the first chunk, total time and output speed, for three sizes of answer."""

from deskmate.llm import get_provider, user
from deskmate.meter import MeteredProvider

PROMPTS = {
    "short": "Reply with one word: is a bicycle a vehicle?",
    "medium": "In two sentences, explain what a derailleur does on a bike.",
    "long": "Write a 300-word guide to fitting a bike helmet. Plain text.",
}

meter = MeteredProvider(get_provider())
labels = []
for round_number in (1, 2):
    for label, prompt in PROMPTS.items():
        stream = meter.stream([user(prompt)], max_tokens=2000)
        for _ in stream:
            pass
        labels.append(f"{label} #{round_number}")

print(
    f"{'prompt':<10} {'out tok':>7} {'first':>6} {'total':>6} "
    f"{'tok/s overall':>13} {'tok/s after first':>17}"
)
for label, call in zip(labels, meter.ledger, strict=True):
    after_first = call.latency_s - call.first_chunk_s
    print(
        f"{label:<10} {call.output_tokens:>7} {call.first_chunk_s:>5.2f}s "
        f"{call.latency_s:>5.2f}s {call.output_tokens / call.latency_s:>13.0f} "
        f"{call.output_tokens / after_first if after_first > 0.01 else float('nan'):>17.0f}"
    )
print()
print(meter.table())
