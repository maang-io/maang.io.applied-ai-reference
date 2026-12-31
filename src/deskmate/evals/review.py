"""Error analysis: read the outputs of one saved run and name what went wrong.

Two passes over a file written by `python -m deskmate.evals --save`:

    uv run python -m deskmate.evals.review RUN.jsonl            # 1. read each failure, write a note
    uv run python -m deskmate.evals.review RUN.jsonl --types    # 2. give each note a failure type
    uv run python -m deskmate.evals.review RUN.jsonl --summary  # count the types

Pass 1 has no list to choose from, on purpose: you write what you see, in your own words.
The types come out of the notes in pass 2. Notes go to RUN.notes.jsonl, one line per case,
so you can stop and carry on later.

Start a type with `system:`, `grader:` or `case:` to say whose fault it is. The summary
groups by that word.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path

from .stats import load_run


def notes_path(run_path: str | Path) -> Path:
    path = Path(run_path)
    return path.with_name(path.stem + ".notes.jsonl")


def load_notes(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    lines = path.read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines if line.strip()]
    return {row["id"]: row for row in rows}


def save_notes(path: Path, notes: dict[str, dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in notes.values():
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def show(row: dict) -> str:
    """One case as you read it: the question, the answer, then every grade."""
    words = len(row["answer"].split())
    lines = [
        f"== {row['id']}  ({row['kind']})  {'pass' if row['passed'] else 'FAIL'}",
        f"Q: {row['question']}",
        "",
        f"A: {row['answer']}",
        f"   [{words} words]",
        "",
    ]
    for g in row["grades"]:
        mark = "pass" if g["passed"] else "FAIL"
        lines.append(f"{mark}  {g['grader']}  {g['reason']}".rstrip())
    return "\n".join(lines)


def write_notes(
    rows: list[dict],
    notes: dict[str, dict],
    *,
    ask: Callable[[str], str] = input,
    out: Callable[[str], None] = print,
) -> int:
    """Pass 1. Show each case that has no note yet and ask for one. Returns how many were added.

    An empty line skips the case. `q` stops.
    """
    added = 0
    todo = [row for row in rows if row["id"] not in notes]
    for number, row in enumerate(todo, start=1):
        out(f"\n[{number}/{len(todo)}]")
        out(show(row))
        text = ask("note> ").strip()
        if text == "q":
            break
        if text:
            notes[row["id"]] = {"id": row["id"], "kind": row["kind"], "note": text, "type": ""}
            added += 1
    return added


def assign_types(
    notes: dict[str, dict],
    *,
    ask: Callable[[str], str] = input,
    out: Callable[[str], None] = print,
) -> int:
    """Pass 2. Show each note with no type and ask for one. Returns how many were set.

    Type a new name, or the number of a type you have already used. `q` stops. The types
    are listed in the order you first used them, so a number keeps its meaning.
    """
    done = 0
    for row in notes.values():
        if row["type"]:
            continue
        known = list(dict.fromkeys(r["type"] for r in notes.values() if r["type"]))
        out(f"\n{row['id']}: {row['note']}")
        for number, name in enumerate(known, start=1):
            out(f"  {number}. {name}")
        text = ask("type> ").strip()
        if text == "q":
            break
        if text.isdigit() and 1 <= int(text) <= len(known):
            text = known[int(text) - 1]
        if text:
            row["type"] = text
            done += 1
    return done


def taxonomy(notes: dict[str, dict]) -> list[tuple[str, list[str]]]:
    """Each failure type with the case ids it holds, most common first."""
    groups: dict[str, list[str]] = {}
    for row in notes.values():
        groups.setdefault(row["type"] or "(no type yet)", []).append(row["id"])
    return sorted(groups.items(), key=lambda item: (-len(item[1]), item[0]))


def summary(notes: dict[str, dict]) -> str:
    groups = taxonomy(notes)
    width = max((len(name) for name, _ in groups), default=10)
    lines = [f"{'failure type':<{width}}  cases"]
    for name, ids in groups:
        lines.append(f"{name:<{width}}  {len(ids):>5}  {', '.join(ids)}")
    lines.append("")
    owners: dict[str, int] = {}
    for name, ids in groups:
        owner = name.split(":")[0] if ":" in name else "(no owner)"
        owners[owner] = owners.get(owner, 0) + len(ids)
    lines.append(f"notes  {len(notes)}")
    for owner, count in sorted(owners.items(), key=lambda item: -item[1]):
        lines.append(f"  {owner:<10} {count}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Read one saved run and name its failures.")
    parser.add_argument("run", help="a file written by `python -m deskmate.evals --save`")
    parser.add_argument("--notes", metavar="PATH", help="the notes file (default: RUN.notes.jsonl)")
    parser.add_argument("--all", action="store_true", help="read the passes as well")
    parser.add_argument("--types", action="store_true", help="pass 2: give each note a type")
    parser.add_argument("--summary", action="store_true", help="print the types and their counts")
    args = parser.parse_args()

    path = Path(args.notes) if args.notes else notes_path(args.run)
    notes = load_notes(path)
    if args.summary:
        print(summary(notes))
        return
    if args.types:
        assign_types(notes)
    else:
        rows = [row for row in load_run(args.run) if args.all or not row["passed"]]
        write_notes(rows, notes)
    save_notes(path, notes)
    print(f"\n{len(notes)} notes in {path}")


if __name__ == "__main__":
    main()
