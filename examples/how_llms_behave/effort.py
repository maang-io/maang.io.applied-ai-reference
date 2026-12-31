"""The same three questions at the default effort and at effort "low", through the SDK."""

import anthropic

from deskmate.assistant import system_prompt
from deskmate.models import resolve_model

QUESTIONS = [
    "How do I start a return?",
    "Can I return a bike I have ridden twice?",
    "What does the warranty not cover?",
]
client = anthropic.Anthropic()
model = resolve_model("anthropic")
system = system_prompt()

print(f"model: {model}")
print(
    f"{'effort':<8} {'blocks':<16} {'words':>5} {'output_tokens':>13} {'thinking_tokens':>15}  "
    "question"
)
for question in QUESTIONS:
    for effort in (None, "low"):
        extra = {"output_config": {"effort": effort}} if effort else {}
        response = client.messages.create(
            model=model,
            max_tokens=2000,
            system=system,
            messages=[{"role": "user", "content": question}],
            **extra,
        )
        text = "".join(b.text for b in response.content if b.type == "text")
        blocks = "+".join(b.type for b in response.content)
        details = response.usage.output_tokens_details
        thinking = details.thinking_tokens if details else "not reported"
        print(
            f"{effort or 'default':<8} {blocks:<16} {len(text.split()):>5} "
            f"{response.usage.output_tokens:>13} {thinking!s:>15}  {question}"
        )
