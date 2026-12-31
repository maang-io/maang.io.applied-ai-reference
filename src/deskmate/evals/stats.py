"""Small statistics for eval results: how much a pass rate can be trusted.

A pass rate is uncertain for two separate reasons:

1. The cases are a sample. With 40 cases, one case is 2.5 points. `wilson` gives an
   interval for the pass rate of ONE run from the number of cases alone.
2. The model's output varies. Run the same version several times and the pass rate moves.
   `summarise` gives the mean, the standard deviation and the range of repeated runs.

`paired` compares two versions on the same cases, which removes most of reason 1.

Run it on files written by `python -m deskmate.evals --save`:

    uv run python -m deskmate.evals.stats runs data/evals/runs/v0-dev-*.jsonl
    uv run python -m deskmate.evals.stats compare --a A1.jsonl A2.jsonl --b B1.jsonl B2.jsonl
    uv run python -m deskmate.evals.stats cases --rate 0.75
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

Z95 = 1.96  # the usual multiplier for a 95% interval


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def stdev(values: list[float]) -> float:
    """Sample standard deviation (divides by n - 1). Zero when there is only one value."""
    if len(values) < 2:
        return 0.0
    m = mean(values)
    return math.sqrt(sum((v - m) ** 2 for v in values) / (len(values) - 1))


@dataclass
class Summary:
    n: int
    mean: float
    stdev: float
    low: float  # the lowest value seen
    high: float  # the highest value seen

    @property
    def band(self) -> tuple[float, float]:
        """mean ± 2 standard deviations: roughly where one more run of the same version lands.

        It is a rough guide, not a guarantee: with 5 runs the standard deviation is itself
        an estimate.
        """
        return (max(0.0, self.mean - 2 * self.stdev), min(1.0, self.mean + 2 * self.stdev))


def summarise(rates: list[float]) -> Summary:
    """The spread of one version's pass rate over repeated runs."""
    return Summary(len(rates), mean(rates), stdev(rates), min(rates), max(rates))


def wilson(passed: int, total: int, z: float = Z95) -> tuple[float, float]:
    """An interval for a pass rate measured once on `total` cases (the Wilson score interval).

    It only knows how many cases there are. It treats the cases as a sample of all the
    questions customers could ask, and says how far the rate on all of them could be from
    the rate on this sample. It behaves sensibly near 0% and 100%, where the simpler
    `p ± z * sqrt(p(1-p)/n)` does not.
    """
    if total == 0:
        return (0.0, 1.0)
    p = passed / total
    centre = p + z * z / (2 * total)
    margin = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    denominator = 1 + z * z / total
    return ((centre - margin) / denominator, (centre + margin) / denominator)


def cases_needed(rate: float, margin: float, z: float = Z95) -> int:
    """Cases needed for a pass rate near `rate` to be known to within ± `margin`.

    The usual approximation n = z² p (1 - p) / margin². Halving the margin needs four
    times the cases.
    """
    return math.ceil(z * z * rate * (1 - rate) / (margin * margin))


@dataclass
class Paired:
    """Two versions on the same cases. A case's score is its pass fraction over the runs."""

    cases: int
    better: list[str]  # ids where B scored higher than A
    worse: list[str]  # ids where B scored lower than A
    mean_a: float
    mean_b: float
    p_value: float  # two-sided sign test on the cases that changed

    @property
    def same(self) -> int:
        return self.cases - len(self.better) - len(self.worse)

    @property
    def difference(self) -> float:
        return self.mean_b - self.mean_a


def sign_test(wins: int, losses: int) -> float:
    """Two-sided exact sign test: if neither version were better, how likely is a split at
    least this uneven among the cases that changed? Small means the change is probably real.
    """
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def paired(a: dict[str, float], b: dict[str, float]) -> Paired:
    """Compare version A with version B case by case.

    `a` and `b` map a case id to a score: True/False for one run, or the fraction of runs
    the case passed. Only cases present in both are compared.
    """
    ids = [i for i in a if i in b]
    if not ids:
        raise ValueError("the two results share no case ids")
    better = [i for i in ids if float(b[i]) > float(a[i])]
    worse = [i for i in ids if float(b[i]) < float(a[i])]
    return Paired(
        cases=len(ids),
        better=better,
        worse=worse,
        mean_a=mean([float(a[i]) for i in ids]),
        mean_b=mean([float(b[i]) for i in ids]),
        p_value=sign_test(len(better), len(worse)),
    )


# -- reading saved runs -------------------------------------------------------


def load_run(path: str | Path) -> list[dict]:
    """The rows of a file written by `python -m deskmate.evals --save`."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def by_kind(rows: list[dict]) -> dict[str, tuple[int, int]]:
    out: dict[str, tuple[int, int]] = {}
    for row in rows:
        done, total = out.get(row["kind"], (0, 0))
        out[row["kind"]] = (done + bool(row["passed"]), total + 1)
    return out


def pass_fraction(runs: list[list[dict]]) -> dict[str, float]:
    """For each case id, the fraction of the runs it passed."""
    counts: dict[str, list[int]] = {}
    for rows in runs:
        for row in rows:
            entry = counts.setdefault(row["id"], [0, 0])
            entry[0] += bool(row["passed"])
            entry[1] += 1
    return {case_id: passed / total for case_id, (passed, total) in counts.items()}


def failed_graders(runs: list[list[dict]]) -> dict[str, list[int]]:
    """For each grader, how many cases it failed in each run."""
    names: list[str] = []
    for rows in runs:
        for row in rows:
            for grade in row["grades"]:
                if grade["grader"] not in names:
                    names.append(grade["grader"])
    return {
        name: [
            sum(1 for row in rows for g in row["grades"] if g["grader"] == name and not g["passed"])
            for rows in runs
        ]
        for name in names
    }


def _pct(value: float) -> str:
    return f"{value:.1%}"


def runs_table(runs: list[list[dict]]) -> str:
    """Per kind and in total: what passed in each run, then the mean and the range."""
    kinds = sorted({row["kind"] for rows in runs for row in rows})
    per_run = [by_kind(rows) for rows in runs]
    head = f"{'kind':<8}" + "".join(f"{f'run {i}':>8}" for i in range(1, len(runs) + 1))
    lines = [head + f"{'mean':>8}  range"]
    for kind in kinds:
        cells = [r.get(kind, (0, 0)) for r in per_run]
        rates = [done / total for done, total in cells if total]
        row = f"{kind:<8}" + "".join(f"{f'{done}/{total}':>8}" for done, total in cells)
        lines.append(row + f"{_pct(mean(rates)):>8}  {_pct(min(rates))} to {_pct(max(rates))}")
    totals = [(sum(bool(r["passed"]) for r in rows), len(rows)) for rows in runs]
    rates = [done / total for done, total in totals]
    s = summarise(rates)
    row = f"{'total':<8}" + "".join(f"{f'{done}/{total}':>8}" for done, total in totals)
    lines.append(row + f"{_pct(s.mean):>8}  {_pct(s.low)} to {_pct(s.high)}")
    lines.append("")
    lines.append("pass rate per run   " + "  ".join(_pct(r) for r in rates))
    lines.append(f"mean                {_pct(s.mean)}")
    lines.append(f"standard deviation  {s.stdev * 100:.1f} points")
    lines.append(f"range               {_pct(s.low)} to {_pct(s.high)}")
    low, high = s.band
    lines.append(f"mean ± 2 sd         {_pct(low)} to {_pct(high)}")
    done, total = totals[0]
    w_low, w_high = wilson(done, total)
    lines.append(
        f"run 1 alone         {done}/{total} = {_pct(done / total)}, "
        f"95% interval from the number of cases: {_pct(w_low)} to {_pct(w_high)}"
    )
    lines.append("")
    lines.append("cases failed by each grader, per run")
    for name, counts in failed_graders(runs).items():
        lines.append(f"  {name:<18}" + "".join(f"{c:>5}" for c in counts))
    fractions = pass_fraction(runs)
    n = len(runs)
    unstable = {i: f for i, f in fractions.items() if 0 < f < 1}
    always_fail = [i for i, f in fractions.items() if f == 0]
    lines.append("")
    lines.append(
        f"cases   {sum(f == 1 for f in fractions.values())} passed every run, "
        f"{len(always_fail)} failed every run, {len(unstable)} changed between runs"
    )
    if always_fail:
        lines.append("failed every run:")
        lines.extend(f"  {i}" for i in always_fail)
    if unstable:
        lines.append("changed between runs (runs passed):")
        lines.extend(f"  {i:<26} {round(f * n)}/{n}" for i, f in unstable.items())
    return "\n".join(lines)


def compare_table(a: list[list[dict]], b: list[list[dict]]) -> str:
    result = paired(pass_fraction(a), pass_fraction(b))
    fa, fb = pass_fraction(a), pass_fraction(b)
    lines = [
        f"A  {len(a)} run(s), mean pass rate {_pct(result.mean_a)}",
        f"B  {len(b)} run(s), mean pass rate {_pct(result.mean_b)}",
        f"difference (B - A)  {result.difference * 100:+.1f} points",
        "",
        f"cases compared  {result.cases}",
        f"B better        {len(result.better)}",
        f"B worse         {len(result.worse)}",
        f"same            {result.same}",
        f"sign test       p = {result.p_value:.3f}  "
        f"({len(result.better)} against {len(result.worse)} among the cases that changed)",
    ]
    for title, ids in (("B better:", result.better), ("B worse:", result.worse)):
        if ids:
            lines.append("")
            lines.append(f"{title:<28}{'A':>6}{'B':>6}")
            for i in ids:
                ca = f"{round(fa[i] * len(a))}/{len(a)}"
                cb = f"{round(fb[i] * len(b))}/{len(b)}"
                lines.append(f"  {i:<26}{ca:>6}{cb:>6}")
    return "\n".join(lines)


def cases_table(rate: float) -> str:
    lines = [f"A pass rate of {rate:.0%}, measured once. 95% interval from the number of cases:"]
    lines.append(f"{'cases':>6}  {'interval':<18} width")
    for n in (20, 40, 60, 100, 200, 400, 1000):
        low, high = wilson(round(rate * n), n)
        lines.append(
            f"{n:>6}  {_pct(low) + ' to ' + _pct(high):<18} {(high - low) * 100:.0f} points"
        )
    lines.append("")
    for margin in (0.10, 0.05, 0.02):
        needed = cases_needed(rate, margin)
        lines.append(f"to know it within ± {margin * 100:.0f} points: about {needed} cases")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Spread and comparison of saved eval runs.")
    sub = parser.add_subparsers(dest="command", required=True)
    runs = sub.add_parser("runs", help="repeated runs of one version: per kind, mean, spread")
    runs.add_argument("files", nargs="+")
    compare = sub.add_parser("compare", help="two versions on the same cases")
    compare.add_argument("--a", nargs="+", required=True, metavar="FILE")
    compare.add_argument("--b", nargs="+", required=True, metavar="FILE")
    cases = sub.add_parser("cases", help="how the interval narrows as cases are added")
    cases.add_argument("--rate", type=float, default=0.8)
    args = parser.parse_args()

    if args.command == "runs":
        print(runs_table([load_run(f) for f in args.files]))
    elif args.command == "compare":
        print(compare_table([load_run(f) for f in args.a], [load_run(f) for f in args.b]))
    else:
        print(cases_table(args.rate))


if __name__ == "__main__":
    main()
