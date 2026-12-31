"""Offline tests for the Evals in Depth lab: the larger dataset, the statistics, synthetic
cases, error analysis, judge calibration and pairwise comparison. No key, nothing is sent."""

import json
import sys
from pathlib import Path

import pytest

from deskmate.assistant import load_articles, system_prompt
from deskmate.evals import Case, judge, load_cases, pairwise, review, scrub, stats, synth
from deskmate.evals import calibrate as cal
from deskmate.evals.dataset import assign_splits
from deskmate.evals.graders import JUDGE_SYSTEM, judge_prompt, plain_text
from deskmate.llm.fake import FakeProvider
from deskmate.prompts import load_prompt

ROOT = Path(__file__).resolve().parents[1]
EVALS = ROOT / "data" / "evals"
V1 = EVALS / "support-v1.jsonl"
RUNS = EVALS / "runs"


def run_cli(module, monkeypatch, capsys, *args, env=None):
    for name, value in (env or {}).items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(sys, "argv", ["prog", *args])
    module.main()
    return capsys.readouterr().out


def replay(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("DESKMATE_REPLAY", "replay")
    monkeypatch.setenv("DESKMATE_RECORDINGS", str(ROOT / "recordings"))


# -- the dataset ---------------------------------------------------------------


def test_v1_has_70_cases_in_two_splits():
    cases = load_cases(V1)
    assert len(cases) == 70
    assert len(load_cases(V1, "dev")) == 49 and len(load_cases(V1, "heldout")) == 21
    assert all(c.criteria and c.source and c.split for c in cases)
    sources = [c.source for c in cases]
    counts = {s: sources.count(s) for s in set(sources)}
    assert counts == {"ticket": 10, "earlier-lab": 11, "written": 34, "synthetic": 15}


def test_every_kind_is_in_both_splits_and_fits_the_report_table():
    cases = load_cases(V1)
    kinds = {c.kind for c in cases}
    assert len(kinds) == 10 and all(len(k) <= 7 for k in kinds)
    assert all(len(c.id) <= 25 for c in cases)
    for split in ("dev", "heldout"):
        assert {c.kind for c in cases if c.split == split} == kinds


def test_the_split_in_the_file_is_the_one_assign_splits_gives():
    cases = load_cases(V1)
    by_kind: dict[str, list[str]] = {}
    for c in cases:
        by_kind.setdefault(c.kind, []).append(c.id)
    expected = assign_splits(by_kind)
    assert {c.id: c.split for c in cases} == expected
    # The order of the ids does not matter: the split depends on the ids, not on file order.
    assert assign_splits({k: list(reversed(v)) for k, v in by_kind.items()}) == expected


def test_loader_rejects_an_unknown_split_and_v0_still_loads():
    with pytest.raises(ValueError, match="unknown split"):
        load_cases(V1, "test")
    with pytest.raises(ValueError, match="no case has split"):
        load_cases(EVALS / "support-v0.jsonl", "dev")
    assert len(load_cases(EVALS / "support-v0.jsonl")) == 20


def test_an_echo_fails_most_of_v1_but_passes_every_unknown_case(monkeypatch, capsys):
    """The echo repeats the question, so a phrase that is in the question passes a code grader.

    Cases about missing information have little the code graders can check, which is why
    this dataset needs the model grader.
    """
    out = run_cli(
        __import__("deskmate.evals.__main__", fromlist=["main"]),
        monkeypatch,
        capsys,
        "--dataset",
        str(V1),
        env={"LLM_PROVIDER": "fake"},
    )
    assert "total   18/70 = 26%" in out and "unknown 9/9" in out


def test_split_option_runs_one_split(monkeypatch, capsys):
    cli = __import__("deskmate.evals.__main__", fromlist=["main"])
    out = run_cli(
        cli,
        monkeypatch,
        capsys,
        "--dataset",
        str(V1),
        "--split",
        "heldout",
        env={"LLM_PROVIDER": "fake"},
    )
    assert "/21 = " in out


# -- statistics ----------------------------------------------------------------


def test_mean_and_sample_standard_deviation():
    assert stats.mean([1, 2, 3, 4]) == 2.5
    assert stats.stdev([2, 4, 4, 4, 5, 5, 7, 9]) == pytest.approx(2.138, abs=0.001)
    assert stats.stdev([0.7]) == 0.0


def test_wilson_interval_matches_a_worked_example():
    low, high = stats.wilson(35, 49)
    assert (round(low, 3), round(high, 3)) == (0.576, 0.822)
    low, high = stats.wilson(20, 20)  # 20 of 20 is not "100% for certain"
    assert high == pytest.approx(1.0) and round(low, 3) == 0.839
    assert stats.wilson(0, 0) == (0.0, 1.0)


def test_cases_needed_grows_with_the_square_of_the_precision():
    assert stats.cases_needed(0.74, 0.10) == 74
    assert stats.cases_needed(0.74, 0.05) == 296


def test_sign_test_and_paired():
    assert stats.sign_test(0, 0) == 1.0
    assert stats.sign_test(4, 3) == 1.0
    assert stats.sign_test(16, 6) == pytest.approx(0.0525, abs=0.0001)
    result = stats.paired(
        {"a": True, "b": False, "c": 0.2, "x": 1}, {"a": True, "b": True, "c": 0.0}
    )
    assert result.cases == 3 and result.better == ["b"] and result.worse == ["c"]
    assert result.same == 1
    with pytest.raises(ValueError):
        stats.paired({"a": 1}, {"b": 1})


def test_five_saved_runs_of_v0_give_the_spread_in_the_readme():
    runs = [stats.load_run(RUNS / f"v0-dev-{i}.jsonl") for i in range(1, 6)]
    rates = [sum(r["passed"] for r in rows) / len(rows) for rows in runs]
    assert [round(r * 49) for r in rates] == [35, 36, 38, 39, 33]
    s = stats.summarise(rates)
    assert round(s.mean, 3) == 0.739 and round(s.stdev * 100, 1) == 4.9
    table = stats.runs_table(runs)
    assert "total      35/49   36/49   38/49   39/49   33/49   73.9%  67.3% to 79.6%" in table
    assert "28 passed every run, 5 failed every run, 16 changed between runs" in table


def test_v1_prompt_against_v0_on_the_same_cases():
    a = [stats.load_run(RUNS / f"v0-dev-{i}.jsonl") for i in range(1, 6)]
    b = [stats.load_run(RUNS / f"v1-dev-{i}.jsonl") for i in range(1, 4)]
    result = stats.paired(stats.pass_fraction(a), stats.pass_fraction(b))
    assert (len(result.better), len(result.worse), result.same) == (16, 6, 27)
    assert round(result.difference * 100, 1) == 10.5
    assert "sign test       p = 0.052" in stats.compare_table(a, b)


def test_stats_cli(monkeypatch, capsys):
    out = run_cli(stats, monkeypatch, capsys, "cases", "--rate", "0.74")
    assert "    40  59.8% to 85.8%     26 points" in out
    out = run_cli(
        stats,
        monkeypatch,
        capsys,
        "compare",
        "--a",
        str(RUNS / "v0-dev-1.jsonl"),
        "--b",
        str(RUNS / "v0-dev-2.jsonl"),
    )
    assert "B better        4" in out and "B worse         3" in out


# -- synthetic cases -----------------------------------------------------------


def test_similarity_counts_shared_content_words():
    a = "How long do I have to return a bike I bought from you?"
    assert synth.similarity(a, a) == 1.0
    assert (
        synth.similarity(
            "Can I change my order after I placed it?",
            "Can I change my order after I've placed it?",
        )
        >= 0.8
    )
    assert synth.similarity(a, "What torque for the stem bolts?") == 0.0
    assert synth.similarity("", a) == 0.0


def test_dedupe_keeps_the_first_and_checks_an_existing_dataset():
    questions = [
        "How long does standard shipping take?",
        "how long does standard shipping take",
        "Is the fork covered?",
    ]
    kept, dropped = synth.dedupe(questions)
    assert kept == [0, 2] and dropped[0][0] == 1 and dropped[0][2] == 1.0
    kept, dropped = synth.dedupe(
        questions, against=["Is the fork covered for long?"], threshold=0.5
    )
    assert kept == [0]


def test_slots_differ_from_call_to_call():
    assert len(synth.slots(5, 0)) == 5
    assert synth.slots(5, 0) != synth.slots(5, 1)


def test_generate_sends_the_article_and_returns_rows():
    llm = FakeProvider([{"cases": [{"question": "q?", "expected": "e", "key_phrases": ["30"]}]}])
    rows = synth.generate(llm, "returns", "You can return most items.", mode="varied", n=1, call=3)
    assert rows == [
        {
            "article": "returns",
            "mode": "varied",
            "call": 3,
            "question": "q?",
            "expected": "e",
            "key_phrases": ["30"],
        }
    ]
    sent = llm.calls[0]["messages"][0].content
    assert '<article name="returns">' in sent and "1. " in sent
    with pytest.raises(ValueError):
        synth.generate(llm, "returns", "x", mode="other", n=1)


def test_the_saved_candidates_give_the_counts_in_the_readme(monkeypatch, capsys):
    """120 generated, 96 left after word-overlap de-duplication, 15 kept after review."""
    syn = EVALS / "synthetic"
    out = run_cli(
        synth,
        monkeypatch,
        capsys,
        "dedupe",
        str(syn / "plain.jsonl"),
        "--show",
        "0",
    )
    assert "plain     60 in, 16 dropped, 44 kept" in out
    out = run_cli(synth, monkeypatch, capsys, "dedupe", str(syn / "varied.jsonl"), "--show", "0")
    assert "varied    60 in, 1 dropped, 59 kept" in out
    out = run_cli(
        synth,
        monkeypatch,
        capsys,
        "dedupe",
        str(syn / "plain.jsonl"),
        str(syn / "varied.jsonl"),
        "--against",
        str(EVALS / "support-v0.jsonl"),
        "--against",
        str(syn / "existing-cases.jsonl"),
        "--show",
        "0",
    )
    assert "dropped     24" in out and "kept        96" in out
    candidates = stats.load_run(syn / "candidates.jsonl")
    reviewed = stats.load_run(syn / "review.jsonl")
    assert len(candidates) == len(reviewed) == 96
    kept = [r for r in reviewed if r["decision"] == "keep"]
    assert len(kept) == 15
    synthetic = {c.id: c for c in load_cases(V1) if c.source == "synthetic"}
    assert {r["case_id"] for r in kept} == set(synthetic)
    assert all(synthetic[r["case_id"]].question == r["question"] for r in kept)
    reasons = [r["reason"] for r in reviewed if r["decision"] == "reject"]
    assert {x: reasons.count(x) for x in set(reasons)} == {
        "repeats": 47,
        "covered": 29,
        "ambiguous": 3,
        "wrong-expected": 2,
    }


def test_generate_refuses_the_fake_provider(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "fake")
    monkeypatch.setattr(sys, "argv", ["synth", "generate", "--out", "x.jsonl"])
    with pytest.raises(SystemExit, match="needs a real provider"):
        synth.main()


# -- personal data -------------------------------------------------------------


def test_scrub_replaces_what_has_a_shape_and_misses_names():
    text, counts = scrub.scrub(
        "Order KB-204817. Mail priya.raman@example.com or call 303-555-0142. Priya"
    )
    assert text == "Order KB-000000. Mail [email] or call [phone]. Priya"
    assert counts == {"email": 1, "order": 1, "phone": 1}
    text, counts = scrub.scrub("Card 4111 1111 1111 1111, call +1 (720) 555-0199.")
    assert text == "Card [card number], call [phone]." and counts == {"card": 1, "phone": 1}
    unchanged = "Covered for 2 years or 500 cycles? Bought on 2026-03-14 for $1,250."
    assert scrub.scrub(unchanged) == (unchanged, {})


# -- error analysis ------------------------------------------------------------

ROW = {
    "id": "a",
    "kind": "edge",
    "question": "q",
    "answer": "one two three",
    "passed": False,
    "grades": [{"grader": "max_words", "passed": False, "reason": "3 words"}],
}


def test_review_two_passes_then_a_count():
    rows = [ROW, {**ROW, "id": "b"}, {**ROW, "id": "c"}]
    notes: dict[str, dict] = {}
    answers = iter(["too long", "", "also too long"])
    shown: list[str] = []
    assert review.write_notes(rows, notes, ask=lambda _: next(answers), out=shown.append) == 2
    assert set(notes) == {"a", "c"} and "[3 words]" in "\n".join(shown)
    assert "FAIL  max_words  3 words" in review.show(ROW)
    # Pass 2: the first note gets a new type; the second reuses it by number.
    answers = iter(["system: over the limit", "1"])
    assert review.assign_types(notes, ask=lambda _: next(answers), out=lambda _: None) == 2
    assert review.taxonomy(notes) == [("system: over the limit", ["a", "c"])]
    assert "system     2" in review.summary(notes)


def test_review_skips_what_has_a_note_and_stops_on_q(tmp_path):
    notes = {"a": {"id": "a", "kind": "edge", "note": "n", "type": ""}}
    asked = []
    review.write_notes(
        [ROW, {**ROW, "id": "b"}], notes, ask=lambda p: asked.append(p) or "q", out=lambda _: None
    )
    assert len(asked) == 1 and set(notes) == {"a"}
    path = tmp_path / "run.notes.jsonl"
    review.save_notes(path, notes)
    assert review.load_notes(path) == notes
    assert review.notes_path("x/run.jsonl") == Path("x/run.notes.jsonl")


def test_the_committed_notes_give_the_taxonomy(monkeypatch, capsys):
    run = RUNS / "v0-dev-1.jsonl"
    failed = [r["id"] for r in stats.load_run(run) if not r["passed"]]
    notes = review.load_notes(review.notes_path(run))
    assert set(notes) == set(failed) and len(failed) == 14
    assert all(n["note"] and n["type"] for n in notes.values())
    top, ids = review.taxonomy(notes)[0]
    assert top == "system: over 80 words, adds what was not asked" and len(ids) == 7
    out = run_cli(review, monkeypatch, capsys, str(run), "--summary")
    assert "  system     11" in out and "  grader     2" in out and "  case       1" in out


# -- graders -------------------------------------------------------------------


def test_plain_text_grader():
    case = Case("c", "normal", "q")
    assert plain_text(case, "The label costs $8. It is 5 to 10 days.").passed
    for bad in (
        "The label costs **$8**.",
        "# Returns\nYes.",
        "Steps:\n- open the order",
        "1. Open the order",
    ):
        assert not plain_text(case, bad).passed
    assert "**" in plain_text(case, "**$8**").reason


def test_prompt_files_hold_the_prompts_in_the_code_word_for_word():
    assert judge_prompt("judge/v1") == JUDGE_SYSTEM
    assert load_prompt("deskmate", "v0").render(articles=load_articles()) == system_prompt()
    v0, v1 = load_prompt("deskmate", "v0").text, load_prompt("deskmate", "v1").text
    added = [line for line in v1.splitlines() if line not in v0.splitlines()]
    assert len(added) == 1 and added[0].startswith("- Answer only what the customer asked.")


def test_a_judge_prompt_with_articles_gets_them():
    assert "{{articles}}" not in judge_prompt("judge/v3")
    assert '<article name="returns">' in judge_prompt("judge/v3")


def test_judge_takes_another_prompt_and_name():
    llm = FakeProvider([{"reasoning": "adds a step", "passed": False}])
    grade = judge(llm, system="only this", name="focus")(Case("c", "normal", "q"), "a")
    assert grade.grader == "focus" and not grade.passed
    assert llm.calls[0]["system"] == "only this"


def test_check_option_adds_a_code_grader(tmp_path, monkeypatch, capsys):
    cli = __import__("deskmate.evals.__main__", fromlist=["main"])
    out = run_cli(
        cli,
        monkeypatch,
        capsys,
        "--dataset",
        str(V1),
        "--split",
        "dev",
        "--answers",
        str(RUNS / "v0-dev-1.jsonl"),
        "--check",
        "plain_text",
        env={"LLM_PROVIDER": "fake"},
    )
    assert "plain_text (markdown: '**')" in out and "total   36/49 = 73%" in out


def test_prompt_option_reads_the_system_prompt_from_a_file(monkeypatch):
    cli = __import__("deskmate.evals.__main__", fromlist=["main"])
    llm = FakeProvider(["hello"])
    system = cli.prompt_system(llm, "deskmate/v1")
    assert system("Is shipping free?").text == "hello"
    assert "Answer only what the customer asked." in llm.calls[0]["system"]


# -- judge calibration ---------------------------------------------------------


def test_the_calibration_set_is_30_answers_half_of_them_bad():
    rows = cal.load_labelled()
    assert len(rows) == 30 and len({r.id for r in rows}) == 30
    assert sum(r.good for r in rows) == 15
    assert all(r.reason and r.source and r.criteria and r.answer for r in rows)
    edited = [r for r in rows if r.source.startswith("hand-edited")]
    assert len(edited) == 3 and all(r.label == "fail" and "Hand-edited" in r.reason for r in edited)


def test_table_agreement_and_kappa():
    rows = cal.load_labelled()
    everything_passes = cal.table(rows, [True] * 30)
    assert everything_passes.agreement == 0.5 and everything_passes.bad_passed == 15
    assert everything_passes.kappa == 0.0  # 50% agreement, and no better than chance
    perfect = cal.table(rows, [r.good for r in rows])
    assert perfect.agreement == 1.0 and perfect.kappa == 1.0
    t = cal.Table(both_pass=13, good_failed=2, bad_passed=1, both_fail=14)
    assert (t.agree, t.total) == (27, 30) and round(t.kappa, 2) == 0.80


def test_calibrate_runs_a_grader_over_the_labelled_answers():
    rows = cal.load_labelled()[:3]  # pass, fail, pass
    llm = FakeProvider(
        [{"reasoning": "r", "passed": p} for p in (True, True, True, True, False, True)]
    )
    result = cal.calibrate(rows, judge(llm), name="t", runs=2)
    assert result.table(0).bad_passed == 1 and result.table(1).agree == 3
    assert [row.id for row, _ in result.disagreements(0)] == ["c02"]
    assert [(row.id, v) for row, v in result.unstable()] == [("c02", [True, False])]
    report = result.report()
    assert (
        "same verdict in all 2 runs: 2/3" in report and "c02  reference fail, judge pass" in report
    )


def test_a_judge_call_with_no_verdict_counts_as_a_fail():
    def broken(case, answer):
        raise ValueError("no structured answer (stop_reason=max_tokens)")

    result = cal.calibrate(cal.load_labelled()[:2], broken)
    assert not result.runs[0][0].passed and "no verdict           2" in result.report()


def test_baseline_needs_no_provider(monkeypatch, capsys):
    out = run_cli(cal, monkeypatch, capsys, "--baseline", "pass", env={"LLM_PROVIDER": "fake"})
    assert "agreement            15/30 = 50%" in out and "bad answers passed   15 of 15" in out


def test_calibrate_refuses_the_fake_provider(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "fake")
    monkeypatch.setattr(sys, "argv", ["calibrate"])
    with pytest.raises(SystemExit, match="needs a real provider"):
        cal.main()


@pytest.mark.parametrize(
    ("label", "agreement", "bad_passed", "good_failed"),
    [
        ("judge/starter", "26/30 = 87%", 2, 2),
        ("judge/v1", "27/30 = 90%", 1, 2),
        ("judge/v2", "28/30 = 93%", 2, 0),
        ("judge/v3", "30/30 = 100%", 0, 0),
    ],
)
def test_the_recorded_judge_runs_replay_without_a_key(
    monkeypatch, capsys, label, agreement, bad_passed, good_failed
):
    """recordings/ holds one real run of each judge version over the 30 labelled answers.

    Each was recorded with `--runs 3`, so the recording holds the third run. If this fails
    after you changed a judge prompt, the help articles or the labelled answers, record
    again: DESKMATE_REPLAY=record uv run python -m deskmate.evals.calibrate --judge NAME
    """
    replay(monkeypatch)
    out = run_cli(cal, monkeypatch, capsys, "--judge", label)
    assert f"agreement            {agreement}" in out
    assert f"bad answers passed   {bad_passed} of 15" in out
    assert f"good answers failed  {good_failed} of 15" in out


def test_the_saved_judge_runs_match_the_recordings():
    for name, per_run in (
        ("starter", [27, 27, 26]),
        ("v1", [27, 27, 27]),
        ("v2", [27, 28, 28]),
        ("v3", [30, 30, 30]),
    ):
        rows = stats.load_run(EVALS / "judge-runs" / f"{name}.jsonl")
        agree = [sum(r["verdicts"][i] == r["label"] for r in rows) for i in range(3)]
        assert agree == per_run, name


# -- pairwise ------------------------------------------------------------------


def test_pairs_file():
    pairs = pairwise.load_pairs()
    assert [p.kind for p in pairs].count("clear") == 8 and len(pairs) == 16
    clear = [p for p in pairs if p.kind == "clear"]
    assert [p.better for p in clear].count("a") == 4  # the good answer is first half the time
    assert all(p.better is None for p in pairs if p.kind == "close")


def test_pairwise_swaps_the_order_and_maps_the_choice_back():
    pair = pairwise.Pair("p", "clear", "q", "c", a="good", b="bad", better="a")
    # Always answers "A": the answer shown first wins both times, so the choice flips.
    llm = FakeProvider([{"reasoning": "r", "better": "A"}, {"reasoning": "r", "better": "A"}])
    (outcome,) = pairwise.run_pairs(llm, "system", [pair])
    assert (outcome.forward, outcome.swapped) == ("a", "b")
    assert not outcome.consistent and outcome.first_shown_picks == 2
    first, second = (c["messages"][0].content for c in llm.calls)
    assert "<answer_A>\ngood" in first and "<answer_A>\nbad" in second
    text = pairwise.report([outcome])
    assert "NO: the answer shown first, both times" in text
    assert "chosen in 2 of 2 calls (100%" in text


def test_the_recorded_pairwise_run_replays_without_a_key(monkeypatch, capsys):
    replay(monkeypatch)
    out = run_cli(pairwise, monkeypatch, capsys)
    assert (
        "clear pairs  8: same choice in both orders 8/8, the better answer in both orders 8/8"
        in out
    )
    assert "close pairs  8: same choice in both orders 7/8" in out
    assert "chosen in 17 of 32 calls (53%" in out
    saved = json.loads((EVALS / "judge-runs" / "pairwise.jsonl").read_text().splitlines()[0])
    assert saved["a_first"] == saved["b_first"] == "a"
