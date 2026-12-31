"""Compare the words you can see in an answer with the output tokens you are billed for."""

from deskmate.assistant import answer
from deskmate.llm import get_provider, user

QUESTIONS = [
    "How do I start a return?",
    "Can I return a bike I have ridden twice?",
    "What does the warranty not cover?",
]
llm = get_provider()
ONE_CHAR = llm.count_tokens([user(".")])  # what an almost empty message counts as

print(f"{'words':>5} {'answer tokens':>13} {'output_tokens':>13}  question")
for question in QUESTIONS:
    result = answer(llm, question)
    # Count the visible answer on its own, less the wrapping every message carries.
    visible = llm.count_tokens([user(result.text)]) - ONE_CHAR + 1
    print(
        f"{len(result.text.split()):>5} {visible:>13} {result.usage.output_tokens:>13}  {question}"
    )
