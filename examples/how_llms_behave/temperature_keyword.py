"""Does the default small Claude model accept temperature=0? One call, straight through the SDK."""

import anthropic

from deskmate.models import resolve_model

client = anthropic.Anthropic()
model = resolve_model("anthropic")
print(f"model: {model}")
try:
    response = client.messages.create(
        model=model,
        max_tokens=1000,
        temperature=0,
        messages=[{"role": "user", "content": "Reply with one word: is a bicycle a vehicle?"}],
    )
    text = "".join(b.text for b in response.content if b.type == "text")
    print(f"accepted. answer: {text!r}")
except anthropic.BadRequestError as error:
    print(f"rejected: HTTP {error.status_code}")
    print(error.message)
