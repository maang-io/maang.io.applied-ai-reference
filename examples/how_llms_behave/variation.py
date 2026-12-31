"""Send one question five times and compare the answers."""

from deskmate.assistant import answer
from deskmate.llm import get_provider

QUESTION = "Can I return a bike after 20 days?"
llm = get_provider()

answers = []
for i in range(1, 6):
    result = answer(llm, QUESTION)
    answers.append(result.text)
    words = len(result.text.split())
    print(
        f"--- run {i}: {words} words, {result.usage.input_tokens} tokens in, "
        f"{result.usage.output_tokens} out"
    )
    print(result.text + "\n")

print(f"distinct answers: {len(set(answers))} of {len(answers)}")
