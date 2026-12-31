"""The model keeps nothing between calls. What it "remembers" is what you send again."""

from deskmate.hello import SYSTEM
from deskmate.llm import get_provider, user

llm = get_provider()


def show(label, result):
    print(f"--- {label}")
    print(result.text)
    print(f"[{result.usage.input_tokens} tokens in, {result.usage.output_tokens} out]\n")


first = [user("Hi, my order number is KB-204817 and I ordered a green Kestrel Tern.")]
reply = llm.complete(first, system=SYSTEM)
show("call 1: the customer gives the order number", reply)

# Call 2 is a new request. Nothing from call 1 is in it.
alone = llm.complete([user("What is my order number?")], system=SYSTEM)
show("call 2: follow-up sent on its own", alone)

# Call 3 sends the first message and the first answer again, then the follow-up.
history = first + [reply.as_message(), user("What is my order number?")]
with_history = llm.complete(history, system=SYSTEM)
show("call 3: follow-up sent with the earlier turns", with_history)
