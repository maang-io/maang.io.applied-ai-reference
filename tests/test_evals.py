from pathlib import Path

import pytest

from deskmate.assistant import answer, system_prompt
from deskmate.evals import Case, contains_all, contains_none, judge, load_cases, max_words, run
from deskmate.llm.fake import FakeProvider

DATASET = Path(__file__).resolve().parents[1] / "data" / "evals" / "support-v0.jsonl"


def test_dataset_loads_and_is_balanced():
    cases = load_cases(DATASET)
    kinds = [c.kind for c in cases]
    assert len(cases) == 20
    assert (kinds.count("normal"), kinds.count("edge"), kinds.count("trap")) == (10, 6, 4)
    assert all(c.criteria for c in cases)


def test_bad_dataset_line_names_the_line(tmp_path):
    path = tmp_path / "d.jsonl"
    path.write_text('{"id": "a", "kind": "normal", "question": "q"}\n{not json}\n')
    with pytest.raises(ValueError, match=":2:"):
        load_cases(path)


def test_code_graders():
    case = Case("c", "edge", "q", must_include=["30", "5 to 10|5-10"], must_not_include=["35"])
    assert contains_all(case, "You have 30 days. Refunds take 5-10 business days.").passed
    missing = contains_all(case, "You have 30 days.")
    assert not missing.passed and "5 to 10" in missing.reason
    assert contains_none(case, "The label costs $8.").passed
    assert not contains_none(case, "The label costs $35.").passed
    assert max_words(5)(case, "one two three").passed
    assert not max_words(2)(case, "one two three").passed


def test_matching_ignores_case_and_thousands_commas():
    case = Case("c", "normal", "q", must_include=["1000 miles", "Lifetime"])
    assert contains_all(case, "A lifetime warranty, or 1,000 miles.").passed


def test_judge_uses_the_criteria_and_returns_a_grade():
    llm = FakeProvider([{"reasoning": "States 30 days.", "passed": True}])
    case = Case("c", "normal", "How long?", criteria="States 30 days.")
    grade = judge(llm)(case, "30 days")
    assert grade.passed and grade.grader == "judge"
    sent = llm.calls[0]["messages"][0].content
    assert "States 30 days." in sent and "How long?" in sent and "<answer>\n30 days" in sent


def test_every_article_is_in_the_system_prompt():
    prompt = system_prompt()
    for name in ("shipping", "returns", "warranty", "assembly", "orders-and-payment", "ebikes"):
        assert f'<article name="{name}">' in prompt


def test_an_echo_fails_the_eval():
    """A harness that passes a system which only repeats the question is broken."""
    llm = FakeProvider()
    report = run(
        load_cases(DATASET), lambda q: answer(llm, q), [contains_all, contains_none, max_words(80)]
    )
    assert report.pass_rate <= 0.10
    assert "total" in report.table()
    assert report.cost == 0.0


def test_report_counts_by_kind():
    llm = FakeProvider(["It takes 5 to 7 business days."])
    cases = load_cases(DATASET)[:2]
    report = run(cases, lambda q: answer(llm, q), [contains_all])
    assert report.passed == 1 and report.by_kind() == {"normal": (1, 2)}


def test_save_writes_one_line_per_case(tmp_path, monkeypatch):
    import json
    import sys

    from deskmate.evals import __main__ as cli

    out = tmp_path / "answers.jsonl"
    monkeypatch.setenv("LLM_PROVIDER", "fake")
    monkeypatch.setattr(sys, "argv", ["evals", "--save", str(out)])
    cli.main()
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(rows) == 20
    assert rows[0]["id"] == "ship-standard-time" and rows[0]["answer"].startswith("echo:")
    assert {g["grader"] for g in rows[0]["grades"]} == {
        "contains_all",
        "contains_none",
        "max_words",
    }


def test_saved_answers_can_be_graded_again_without_calling_the_assistant(
    tmp_path, monkeypatch, capsys
):
    import sys

    from deskmate.evals import __main__ as cli

    out = tmp_path / "answers.jsonl"
    monkeypatch.setenv("LLM_PROVIDER", "fake")
    monkeypatch.setattr(sys, "argv", ["evals", "--save", str(out)])
    cli.main()
    first = capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", ["evals", "--answers", str(out)])
    cli.main()
    second = capsys.readouterr().out
    assert "total   2/20 = 10%" in first and "total   2/20 = 10%" in second
    assert "tokens  0 in, 0 out" in second  # nothing was sent to a model


def test_judge_refuses_the_fake_provider(monkeypatch):
    import sys

    from deskmate.evals import __main__ as cli

    monkeypatch.setenv("LLM_PROVIDER", "fake")
    monkeypatch.setattr(sys, "argv", ["evals", "--judge"])
    with pytest.raises(SystemExit, match="needs a real provider"):
        cli.main()


def test_the_payment_case_rejects_a_wrong_no():
    case = next(c for c in load_cases(DATASET) if c.id == "payment-methods")
    assert contains_all(case, "Yes, we accept PayPal.").passed
    wrong = "No, we do not accept PayPal."
    assert not (contains_all(case, wrong).passed and contains_none(case, wrong).passed)


def test_the_recorded_run_replays_without_a_key(monkeypatch, capsys):
    """recordings/ holds one real run of the eval. Replaying it needs no key and never changes.

    If this fails after you changed the prompt, the help articles or the dataset, record again:
    DESKMATE_REPLAY=record uv run python -m deskmate.evals --judge
    """
    import sys

    from deskmate.evals import __main__ as cli

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("DESKMATE_REPLAY", "replay")
    monkeypatch.setenv("DESKMATE_RECORDINGS", str(DATASET.parents[2] / "recordings"))
    monkeypatch.setattr(sys, "argv", ["evals", "--judge"])
    cli.main()
    out = capsys.readouterr().out
    assert "total   18/20 = 90%" in out
    assert "return-refund-time        normal  FAIL    max_words (82 words)" in out
