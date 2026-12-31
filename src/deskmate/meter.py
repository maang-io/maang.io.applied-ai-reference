"""A token and cost meter: wrap a provider so every call is counted, priced and timed.

    meter = MeteredProvider(get_provider(), budget_usd=0.05)
    answer(meter, "How do I start a return?")
    print(meter.table())

Run it: `uv run python -m deskmate.meter [--budget DOLLARS] [--stream] [--ledger PATH]`
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

from .llm import Provider, TextStream, TokenCounter, get_provider, user
from .llm.base import T
from .llm.types import Completion, Message, ToolSpec
from .models import cost_usd, model_info, resolve_model


class BudgetExceeded(RuntimeError):
    """Raised before a call is sent, when the spend limit would not allow it."""

    def __init__(self, spent: float, limit: float, next_call: float = 0.0):
        self.spent = spent
        self.limit = limit
        self.next_call = next_call
        detail = f"spent ${spent:.6f} of ${limit:.6f}"
        if next_call:
            detail += f", and the next call's input alone would add ${next_call:.6f}"
        super().__init__(f"budget exceeded: {detail}; the call was not sent")


@dataclass
class Call:
    """One row of the ledger: one model call."""

    operation: str  # complete | stream | structured
    provider: str
    model: str
    input_tokens: int  # total input, cached tokens included
    output_tokens: int
    cached_input_tokens: int
    cost_usd: float | None  # None when models.yml has no price for the model
    latency_s: float
    first_chunk_s: float | None = None  # streams only: time until the first text arrived
    counted_input_tokens: int | None = None  # the count made before sending, if any


@dataclass
class Totals:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0
    cost_usd: float = 0.0
    latency_s: float = 0.0
    unpriced_calls: int = 0  # calls whose cost is unknown, so cost_usd leaves them out


class MeteredProvider:
    """Wraps any provider. It has the same three methods, so callers do not change.

    budget_usd  stop sending once this much has been spent. The check runs before each
                call: a call that starts under the limit is allowed to finish over it.
    count_first count the input tokens before each call (needs a provider with
                `count_tokens`). The count goes in the ledger, and a call whose input
                alone would pass the budget is refused.
    ledger_path also append each row to this file, one JSON object per line.
    """

    def __init__(
        self,
        inner: Provider,
        *,
        budget_usd: float | None = None,
        count_first: bool = False,
        ledger_path: str | Path | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ):
        self.inner = inner
        self.name = inner.name
        self.budget_usd = budget_usd
        self.count_first = count_first
        self.ledger_path = Path(ledger_path) if ledger_path else None
        self.clock = clock
        self.ledger: list[Call] = []

    # -- reading the meter --------------------------------------------------

    @property
    def spent_usd(self) -> float:
        return sum(c.cost_usd or 0.0 for c in self.ledger)

    def totals(self) -> Totals:
        t = Totals()
        for c in self.ledger:
            t.calls += 1
            t.input_tokens += c.input_tokens
            t.output_tokens += c.output_tokens
            t.cached_input_tokens += c.cached_input_tokens
            t.latency_s += c.latency_s
            if c.cost_usd is None:
                t.unpriced_calls += 1
            else:
                t.cost_usd += c.cost_usd
        return t

    def table(self) -> str:
        head = (
            f"{'#':>2}  {'op':<10} {'model':<18} {'counted':>7} {'in':>6} {'cached':>6} "
            f"{'out':>5} {'cost':>10} {'first':>6} {'total':>6}"
        )
        lines = [head]
        for i, c in enumerate(self.ledger, 1):
            counted = "-" if c.counted_input_tokens is None else str(c.counted_input_tokens)
            cost = "unknown" if c.cost_usd is None else f"${c.cost_usd:.6f}"
            first = "-" if c.first_chunk_s is None else f"{c.first_chunk_s:.2f}s"
            lines.append(
                f"{i:>2}  {c.operation:<10} {c.model:<18} {counted:>7} {c.input_tokens:>6} "
                f"{c.cached_input_tokens:>6} {c.output_tokens:>5} {cost:>10} {first:>6} "
                f"{c.latency_s:>5.2f}s"
            )
        t = self.totals()
        lines.append("")
        lines.append(f"calls   {t.calls}")
        lines.append(f"tokens  {t.input_tokens} in, {t.output_tokens} out")
        cost_line = f"cost    ${t.cost_usd:.6f}"
        if t.unpriced_calls:
            cost_line += f" ({t.unpriced_calls} calls have no price in models.yml)"
        lines.append(cost_line)
        lines.append(f"time    {t.latency_s:.2f}s")
        if self.budget_usd is not None:
            lines.append(f"budget  ${self.budget_usd:.6f}")
        return "\n".join(lines)

    # -- before and after each call -----------------------------------------

    def _before(self, messages: list[Message], system: str | None, model: str | None) -> int | None:
        """Refuse the call if the budget does not allow it. Returns the token count, if made."""
        spent = self.spent_usd
        if self.budget_usd is not None and spent >= self.budget_usd:
            raise BudgetExceeded(spent, self.budget_usd)
        if not self.count_first or not isinstance(self.inner, TokenCounter):
            return None
        try:
            counted = self.inner.count_tokens(messages, system=system, model=model)
        except NotImplementedError:
            return None
        if self.budget_usd is not None:
            price = model_info(self.name, resolve_model(self.name, model)).get("input")
            input_cost = counted * (price or 0.0) / 1_000_000
            if spent + input_cost > self.budget_usd:
                raise BudgetExceeded(spent, self.budget_usd, input_cost)
        return counted

    def _record(
        self,
        operation: str,
        completion: Completion,
        latency_s: float,
        counted: int | None,
        first_chunk_s: float | None = None,
    ) -> None:
        call = Call(
            operation=operation,
            provider=completion.provider,
            model=completion.model,
            input_tokens=completion.usage.input_tokens,
            output_tokens=completion.usage.output_tokens,
            cached_input_tokens=completion.usage.cached_input_tokens,
            cost_usd=cost_usd(completion.provider, completion.model, completion.usage),
            latency_s=latency_s,
            first_chunk_s=first_chunk_s,
            counted_input_tokens=counted,
        )
        self.ledger.append(call)
        if self.ledger_path:
            with self.ledger_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(asdict(call)) + "\n")

    # -- the interface ------------------------------------------------------

    def complete(
        self,
        messages: list[Message],
        *,
        system: str | None = None,
        model: str | None = None,
        max_tokens: int = 16000,
        tools: list[ToolSpec] | None = None,
    ) -> Completion:
        counted = self._before(messages, system, model)
        started = self.clock()
        result = self.inner.complete(
            messages, system=system, model=model, max_tokens=max_tokens, tools=tools
        )
        self._record("complete", result, self.clock() - started, counted)
        return result

    def stream(
        self,
        messages: list[Message],
        *,
        system: str | None = None,
        model: str | None = None,
        max_tokens: int = 64000,
    ) -> TextStream:
        counted = self._before(messages, system, model)
        started = self.clock()
        live = self.inner.stream(messages, system=system, model=model, max_tokens=max_tokens)
        first: list[float] = []

        def chunks():
            for piece in live:
                if not first:
                    first.append(self.clock() - started)
                yield piece

        def finish() -> Completion:
            # Usage arrives at the end of a stream, so the row is written here.
            assert live.completion is not None
            self._record(
                "stream",
                live.completion,
                self.clock() - started,
                counted,
                first[0] if first else None,
            )
            return live.completion

        return TextStream(chunks(), finish)

    def structured(
        self,
        messages: list[Message],
        schema: type[T],
        *,
        system: str | None = None,
        model: str | None = None,
        max_tokens: int = 16000,
    ) -> tuple[T, Completion]:
        counted = self._before(messages, system, model)
        started = self.clock()
        parsed, completion = self.inner.structured(
            messages, schema, system=system, model=model, max_tokens=max_tokens
        )
        self._record("structured", completion, self.clock() - started, counted)
        return parsed, completion

    def count_tokens(
        self,
        messages: list[Message],
        *,
        system: str | None = None,
        model: str | None = None,
    ) -> int:
        """Passed straight through. Counting does not run the model, so it is not a ledger row."""
        return self.inner.count_tokens(messages, system=system, model=model)


# -- command line -----------------------------------------------------------

QUESTIONS = [
    "Do you ship to Canada, and will I pay duties?",
    "Can I return a bike I have ridden twice?",
    "How do I start a return?",
    "My order KB-204817 has not moved in six days. Where is it?",
    "What does the warranty not cover?",
]


def main() -> None:
    from .assistant import system_prompt

    parser = argparse.ArgumentParser(description="Run DeskMate questions through the meter.")
    parser.add_argument("questions", nargs="*", help="questions to ask (default: five built in)")
    parser.add_argument("--budget", type=float, metavar="DOLLARS", help="stop at this spend")
    parser.add_argument("--stream", action="store_true", help="stream, to time the first chunk")
    parser.add_argument("--ledger", metavar="PATH", help="also append each call as a JSON line")
    parser.add_argument("--answers", action="store_true", help="print each answer as well")
    args = parser.parse_args()

    meter = MeteredProvider(
        get_provider(), budget_usd=args.budget, count_first=True, ledger_path=args.ledger
    )
    system = system_prompt()
    stopped = None
    for question in args.questions or QUESTIONS:
        try:
            if args.stream:
                stream = meter.stream([user(question)], system=system, max_tokens=2000)
                text = "".join(stream)
            else:
                text = meter.complete([user(question)], system=system, max_tokens=2000).text
        except BudgetExceeded as error:
            stopped = error
            break
        if args.answers:
            print(f"Q: {question}\nA: {text}\n")

    print(meter.table())
    if stopped:
        print(f"\nstopped: {stopped}")
        sys.exit(1)


if __name__ == "__main__":
    main()
