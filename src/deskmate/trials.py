"""Try one prompt version on a few inputs, several times each, and count what passed.

    report = run_trials(llm, load_prompt("triage", "rules"), SETS["triage"].trials, runs=3)
    print(report.table())

Each input has one plain Python check: a function that takes the model's output and returns
None when it is acceptable, or a short reason when it is not. That is all this module does.
It is a quick way to see whether a prompt change helped. The eval lab replaces it with a
dataset, graders and a report.

Run it: `uv run python -m deskmate.trials SET [--version V] [--runs N] [--show ID] [--save PATH]`
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from .assistant import load_articles
from .llm import Provider, get_provider, user
from .meter import BudgetExceeded, MeteredProvider
from .prompts import Prompt, PromptError, load_prompt, versions

Check = Callable[[str], "str | None"]  # None: the output passes. A string: why it fails.


@dataclass
class Trial:
    """One input and the check its output must pass."""

    id: str
    text: str
    check: Check


@dataclass
class TrialSet:
    name: str
    prompt: str  # the prompt name under prompts/
    trials: list[Trial]
    about: str = ""


@dataclass
class Outcome:
    trial_id: str
    run: int  # 1, 2, 3, ...
    output: str
    failure: str | None  # None means the check passed
    output_tokens: int = 0  # as billed: on a model that thinks first, more than the text
    stop_reason: str = "end"

    @property
    def passed(self) -> bool:
        return self.failure is None


@dataclass
class TrialReport:
    prompt: Prompt
    trials: list[Trial]
    runs: int
    outcomes: list[Outcome] = field(default_factory=list)

    def passed_in_run(self, run: int) -> int:
        return sum(o.passed for o in self.outcomes if o.run == run)

    @property
    def passed(self) -> int:
        return sum(o.passed for o in self.outcomes)

    def of(self, trial_id: str) -> list[Outcome]:
        return [o for o in self.outcomes if o.trial_id == trial_id]

    def table(self) -> str:
        width = max(len(t.id) for t in self.trials)
        width = max(width, len("passed"))
        head = f"{'input':<{width}}  " + "  ".join(f"{run:<5}" for run in range(1, self.runs + 1))
        lines = [head + "  first failure"]
        for trial in self.trials:
            outcomes = self.of(trial.id)
            cells = "  ".join(f"{'pass' if o.passed else 'FAIL':<5}" for o in outcomes)
            failed = next((o for o in outcomes if not o.passed), None)
            reason = f"  run {failed.run}: {failed.failure}" if failed else ""
            lines.append(f"{trial.id:<{width}}  {cells}{reason}")
        n = len(self.trials)
        counts = "  ".join(
            f"{f'{self.passed_in_run(run)}/{n}':<5}" for run in range(1, self.runs + 1)
        )
        lines.append("")
        lines.append(f"{'passed':<{width}}  {counts}  total {self.passed}/{n * self.runs}")
        return "\n".join(lines)


# Values for the fields a prompt file may use, apart from {{input}}.
FIELDS: dict[str, Callable[[], str]] = {"articles": load_articles}


def build_request(prompt: Prompt, text: str) -> tuple[str | None, str]:
    """The (system prompt, user message) to send for one input.

    A prompt with an `{{input}}` field is a whole-message template: the input is placed
    inside it and everything goes in the user message. Any other prompt is a system prompt,
    and the input is the user message.
    """
    values = {}
    for name in prompt.fields:
        if name == "input":
            values[name] = text
        elif name in FIELDS:
            values[name] = FIELDS[name]()
        else:
            raise PromptError(f"prompt {prompt.label} uses a field trials cannot fill: {name}")
    rendered = prompt.render(**values)
    if "input" in values:
        return None, rendered
    return rendered, text


def run_trials(
    llm: Provider,
    prompt: Prompt,
    trials: list[Trial],
    *,
    runs: int = 3,
    max_tokens: int = 2000,
) -> TrialReport:
    """Run every input `runs` times. One run is one pass over all the inputs."""
    report = TrialReport(prompt=prompt, trials=trials, runs=runs)
    for run in range(1, runs + 1):
        for trial in trials:
            system, message = build_request(prompt, trial.text)
            try:
                result = llm.complete([user(message)], system=system, max_tokens=max_tokens)
            except BudgetExceeded:
                raise
            except Exception as error:  # a call that raises is a failure of that input
                failure = f"the call raised {type(error).__name__}"
                report.outcomes.append(Outcome(trial.id, run, "", failure))
                continue
            if result.stop_reason == "end":
                failure = trial.check(result.text)
            else:
                # Cut off or declined: whatever text there is, it is not a finished answer.
                failure = (
                    f"stopped early ({result.stop_reason}) "
                    f"after {result.usage.output_tokens} output tokens"
                )
            report.outcomes.append(
                Outcome(
                    trial.id,
                    run,
                    result.text,
                    failure,
                    result.usage.output_tokens,
                    result.stop_reason,
                )
            )
    return report


# -- checks: small builders for the usual cases ------------------------------


def _plain(text: str) -> str:
    return text.lower().replace("\u2019", "'").replace(",", "")


def says(*needles: str) -> Check:
    """Every needle must appear, ignoring case. `a|b` means either a or b."""

    def check(output: str) -> str | None:
        text = _plain(output)
        for needle in needles:
            if not any(option.lower() in text for option in needle.split("|")):
                return f"does not say {needle!r}"
        return None

    return check


def avoids(*needles: str) -> Check:
    """No needle may appear, ignoring case."""

    def check(output: str) -> str | None:
        text = _plain(output)
        for needle in needles:
            if needle.lower() in text:
                return f"says {needle!r}"
        return None

    return check


def max_words(limit: int) -> Check:
    def check(output: str) -> str | None:
        words = len(output.split())
        return f"{words} words, limit {limit}" if words > limit else None

    return check


def plain_text(output: str) -> str | None:
    """No Markdown: no headings, bullets, bold or tables."""
    if re.search(r"^\s*(#{1,6} |[-*] |\d+\. |\|)", output, re.MULTILINE) or "**" in output:
        return "uses Markdown"
    return None


def all_of(*checks: Check) -> Check:
    """Pass only if every check passes. Reports the first one that fails."""

    def check(output: str) -> str | None:
        for one in checks:
            failure = one(output)
            if failure:
                return failure
        return None

    return check


# -- command line -----------------------------------------------------------


def save(report: TrialReport, path: str) -> None:
    """One JSON line per call: the input, the output and the check's verdict."""
    texts = {t.id: t.text for t in report.trials}
    with Path(path).open("w", encoding="utf-8") as f:
        for o in report.outcomes:
            row = {
                "prompt": report.prompt.label,
                "input": o.trial_id,
                "run": o.run,
                "text": texts[o.trial_id],
                "output": o.output,
                "passed": o.passed,
                "failure": o.failure,
                "output_tokens": o.output_tokens,
                "stop_reason": o.stop_reason,
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    from .trial_sets import SETS

    parser = argparse.ArgumentParser(description="Try a prompt version on a few inputs.")
    parser.add_argument("set", nargs="?", help="the input set (run with no argument to list them)")
    parser.add_argument("--version", "-v", help="prompt version (default: the highest vN)")
    parser.add_argument("--runs", type=int, default=3, help="times to run each input (default 3)")
    parser.add_argument("--show", metavar="ID", help="print every output for one input")
    parser.add_argument("--save", metavar="PATH", help="write every output as JSON lines")
    parser.add_argument("--budget", type=float, metavar="DOLLARS", help="stop at this spend")
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=2000,
        help="output limit for each call, thinking included (default 2000)",
    )
    args = parser.parse_args()

    if not args.set:
        for name, trial_set in SETS.items():
            available = ", ".join(versions(trial_set.prompt))
            print(f"{name:<14} {len(trial_set.trials):>2} inputs  {trial_set.about}")
            print(f"{'':<14} prompt {trial_set.prompt}: {available}")
        return
    if args.set not in SETS:
        sys.exit(f"unknown set {args.set!r}; choose one of: {', '.join(SETS)}")
    trial_set = SETS[args.set]
    try:
        prompt = load_prompt(trial_set.prompt, args.version)
    except PromptError as error:
        sys.exit(str(error))

    meter = MeteredProvider(get_provider(), budget_usd=args.budget)
    print(
        f"prompt  {prompt.label}    set  {trial_set.name} ({len(trial_set.trials)} inputs)"
        f"    runs  {args.runs}\n"
    )
    if os.environ.get("DESKMATE_REPLAY") == "replay" and args.runs > 1:
        print("replay: every run returns the same recorded answer, so the runs are identical\n")
    try:
        report = run_trials(
            meter, prompt, trial_set.trials, runs=args.runs, max_tokens=args.max_tokens
        )
    except BudgetExceeded as error:
        sys.exit(f"stopped: {error}")

    print(report.table())
    totals = meter.totals()
    per_call = totals.input_tokens // max(totals.calls, 1)
    print(
        f"tokens  {totals.input_tokens} in, {totals.output_tokens} out"
        f"  ({per_call} in per call, {totals.calls} calls)"
    )
    cost = f"cost    ${totals.cost_usd:.6f}"
    if totals.unpriced_calls:
        cost += f" ({totals.unpriced_calls} calls have no price in models.yml)"
    print(cost)
    print(f"time    {totals.latency_s:.1f}s")

    if args.show:
        outcomes = report.of(args.show)
        if not outcomes:
            sys.exit(f"no input with id {args.show!r} in set {trial_set.name}")
        print(f"\n--- {args.show}: {next(t.text for t in report.trials if t.id == args.show)!r}")
        for o in outcomes:
            verdict = "pass" if o.passed else f"FAIL ({o.failure})"
            print(f"\nrun {o.run}: {verdict}\n{o.output}")
    if args.save:
        save(report, args.save)
        print(f"\nsaved {len(report.outcomes)} outputs to {args.save}")


if __name__ == "__main__":
    main()
