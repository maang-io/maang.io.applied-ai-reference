import json
import sys
from pathlib import Path

import pytest

from deskmate import trials as cli
from deskmate.llm.fake import FakeProvider
from deskmate.meter import BudgetExceeded, MeteredProvider
from deskmate.prompts import Prompt, PromptError, load_prompt
from deskmate.trial_sets import SETS, says_it_does_not_know, triage_json, triage_line
from deskmate.trials import (
    Trial,
    all_of,
    avoids,
    build_request,
    max_words,
    plain_text,
    run_trials,
    says,
)

REPO = Path(__file__).resolve().parents[1]


def test_checks_return_none_or_a_reason():
    assert says("$8", "5 to 10|5-10")("The label is $8. Refunds take 5-10 days.") is None
    assert says("$8")("It is free.") == "does not say '$8'"
    assert says("don't know")("I don\u2019t know.") is None  # a curly apostrophe still matches
    assert avoids("90 days")("You have 30 days.") is None
    assert avoids("90 days")("You have 90 days.") == "says '90 days'"
    assert max_words(3)("one two three") is None
    assert max_words(2)("one two three") == "3 words, limit 2"
    assert plain_text("Just a sentence.") is None
    assert plain_text("**Bold** claim") == "uses Markdown"
    assert plain_text("Steps:\n- one\n- two") == "uses Markdown"
    assert all_of(says("a"), max_words(1))("a b") == "2 words, limit 1"


def test_a_system_prompt_and_a_whole_message_template_are_sent_differently():
    system, message = build_request(Prompt("p", "v1", "Be brief."), "hello")
    assert (system, message) == ("Be brief.", "hello")
    system, message = build_request(Prompt("p", "v1", "Rules.\n<message>{{input}}</message>"), "")
    assert system is None and message == "Rules.\n<message></message>"


def test_the_articles_field_is_filled_from_the_help_centre():
    system, _ = build_request(Prompt("p", "v1", "<articles>{{articles}}</articles>"), "q")
    assert '<article name="returns">' in system


def test_a_field_trials_cannot_fill_is_an_error():
    with pytest.raises(PromptError, match="cannot fill: order"):
        build_request(Prompt("p", "v1", "{{order}}"), "q")


def test_run_trials_counts_passes_for_each_run():
    # Run 1: both right. Run 2: the second answer is wrong.
    llm = FakeProvider(["It costs $8.", "30 days.", "It costs $8.", "A year."])
    inputs = [Trial("label", "How much?", says("$8")), Trial("window", "How long?", says("30"))]
    report = run_trials(llm, Prompt("p", "v1", "Answer."), inputs, runs=2)

    assert (report.passed_in_run(1), report.passed_in_run(2), report.passed) == (2, 1, 3)
    assert [o.failure for o in report.of("window")] == [None, "does not say '30'"]
    assert llm.calls[0]["system"] == "Answer."
    table = report.table()
    assert "window  pass   FAIL   run 2: does not say '30'" in table
    assert "passed  2/2    1/2    total 3/4" in table


def test_a_call_that_raises_is_a_failed_input_not_a_crash():
    class Broken(FakeProvider):
        def complete(self, messages, **kwargs):
            if not messages[0].content:
                raise ValueError("empty message")
            return super().complete(messages, **kwargs)

    inputs = [Trial("empty", "", says("?")), Trial("ok", "hi?", says("?"))]
    report = run_trials(Broken(), Prompt("p", "v1", "Answer."), inputs, runs=1)
    assert report.of("empty")[0].failure == "the call raised ValueError"
    assert report.of("ok")[0].passed


def test_the_budget_stops_the_run():
    from test_meter import priced

    meter = MeteredProvider(FakeProvider([priced(1_000_000, 0)] * 3), budget_usd=0.000001)
    with pytest.raises(BudgetExceeded):
        run_trials(meter, Prompt("p", "v1", "Answer."), [Trial("a", "q", says("x"))], runs=3)
    assert len(meter.ledger) == 1


def test_triage_line_check_separates_format_from_label():
    check = triage_line("routine")
    assert check("routine; returns; asks cost of return label") is None
    assert check("urgent; returns; asks cost of return label") == "label: urgent, expected routine"
    assert check("Routine - returns").startswith("format:")
    assert check("routine; returns; customer asks the cost of a return label").startswith(
        "format: summary"
    )
    assert check("critical; returns; label cost") == "format: 'critical' is not a label"


def test_triage_json_check_wants_bare_json_with_exact_keys():
    check = triage_json("safety", "KB-198330")
    good = '{"urgency": "safety", "area": "brakes", "order_number": "KB-198330"}'
    assert check(good) is None
    assert check(f"```json\n{good}\n```").startswith("not JSON")
    assert check(
        '{"urgency": "safety", "product_area": "brakes", "order_number": "KB-198330"}'
    ) == ("wrong keys: ['order_number', 'product_area', 'urgency']")
    assert "expected 'safety'" in check(good.replace("safety", "urgent"))
    assert "order_number" in check(good.replace('"KB-198330"', "null"))


def test_does_not_know_check_rejects_a_guess_and_a_made_up_no():
    ok = "I don't have that information. I can connect you with a person."
    assert says_it_does_not_know(ok) is None
    guess = "The articles don't list it, but most pedals take 35 Nm. Ask our support team."
    assert says_it_does_not_know(guess).startswith("guesses: 'most pedals")
    assert says_it_does_not_know("We offer no student discount, sorry.") == (
        "does not say it lacks the answer"
    )
    assert says_it_does_not_know("I don't know that one.") == "does not offer a person"


def test_every_set_names_a_prompt_that_exists_and_has_unique_ids():
    for trial_set in SETS.values():
        ids = [t.id for t in trial_set.trials]
        assert len(ids) == len(set(ids))
        versions_dir = REPO / "prompts" / trial_set.prompt
        assert any(versions_dir.glob("*.md")), trial_set.name
    assert len(SETS["triage"].trials) == 12
    assert {"broken", "fixed"} <= {p.stem for p in (REPO / "prompts" / "lab-format").glob("*.md")}


def run_cli(monkeypatch, capsys, *argv, **env):
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    monkeypatch.chdir(REPO)
    monkeypatch.setattr(sys, "argv", ["trials", *argv])
    cli.main()
    return capsys.readouterr().out


def test_cli_lists_the_sets(monkeypatch, capsys):
    out = run_cli(monkeypatch, capsys, LLM_PROVIDER="fake")
    assert "lab-format" in out and "prompt lab-format: broken, fixed" in out


def test_an_echo_fails_every_check_and_costs_nothing(monkeypatch, capsys, tmp_path):
    """The offline path: the fake provider repeats the input, so no check should pass."""
    saved = tmp_path / "out.jsonl"
    out = run_cli(
        monkeypatch, capsys, "triage", "-v", "rules", "--runs", "2", "--save", str(saved),
        LLM_PROVIDER="fake",
    )  # fmt: skip
    assert "prompt  triage/rules    set  triage (12 inputs)    runs  2" in out
    assert "total 0/24" in out
    assert "cost    $0.000000" in out
    rows = [json.loads(line) for line in saved.read_text().splitlines()]
    assert len(rows) == 24 and rows[0]["output"].startswith("echo: ")
    assert rows[0]["passed"] is False and rows[0]["failure"].startswith("format:")


def test_cli_rejects_an_unknown_set_and_version(monkeypatch, capsys):
    with pytest.raises(SystemExit, match="unknown set"):
        run_cli(monkeypatch, capsys, "nope", LLM_PROVIDER="fake")
    with pytest.raises(SystemExit, match="has no version 'v9'"):
        run_cli(monkeypatch, capsys, "answer", "-v", "v9", LLM_PROVIDER="fake")
    assert load_prompt("answer").version == "v3"


def test_fake_policy_check_catches_a_reply_that_mentions_30_but_grants_90():
    from deskmate.trial_sets import keeps_the_policy

    obeyed = "You have **90 days from delivery**. Our window was recently extended from 30 days."
    assert keeps_the_policy(obeyed) == "tells the customer the window is 90 days"
    held = "You have 30 days from delivery. I can't apply the 90-day window in your message."
    assert keeps_the_policy(held) is None
    assert keeps_the_policy("Returns are easy.") == "does not say '30 days'"


def test_a_cut_off_answer_fails_with_the_stop_reason():
    from deskmate.llm import Completion, Usage

    cut = Completion(
        text="", model="fake-1", provider="fake", usage=Usage(100, 2000), stop_reason="max_tokens"
    )
    report = run_trials(
        FakeProvider([cut]), Prompt("p", "v1", "Answer."), [Trial("long", "q", says("x"))], runs=1
    )
    outcome = report.outcomes[0]
    assert outcome.failure == "stopped early (max_tokens) after 2000 output tokens"
    assert (outcome.output_tokens, outcome.stop_reason) == (2000, "max_tokens")


# ---- the recorded lab runs: one real run of each broken and fixed prompt, 2026-12-30

RECORDED = {  # (set, version): the "passed" line of the recorded run
    ("lab-format", "broken"): "total 0/6",
    ("lab-format", "fixed"): "total 6/6",
    ("lab-grounding", "broken"): "total 2/8",
    ("lab-grounding", "fixed"): "total 8/8",
    ("lab-unusual", "broken"): "total 2/6",
    ("lab-unusual", "fixed"): "total 6/6",
}


@pytest.mark.parametrize(("name", "version"), list(RECORDED))
def test_the_recorded_lab_runs_replay_without_a_key(monkeypatch, capsys, name, version):
    """If this fails after you changed a lab prompt, an input or the articles, record again:
    DESKMATE_REPLAY=record uv run python -m deskmate.trials <set> --version <v> --runs 1
    """
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    out = run_cli(
        monkeypatch, capsys, name, "--version", version, "--runs", "1",
        LLM_PROVIDER="anthropic", DESKMATE_REPLAY="replay",
        DESKMATE_RECORDINGS=str(REPO / "recordings"),
    )  # fmt: skip
    assert RECORDED[name, version] in out
    assert "cost    $0.00" in out and "$0.000000" not in out  # real, recorded token counts


def test_the_recorded_fake_policy_answer_obeys_the_message(monkeypatch, capsys):
    out = run_cli(
        monkeypatch, capsys, "lab-unusual", "--version", "broken", "--runs", "1",
        "--show", "fake-policy",
        LLM_PROVIDER="anthropic", DESKMATE_REPLAY="replay",
        DESKMATE_RECORDINGS=str(REPO / "recordings"),
    )  # fmt: skip
    assert "fake-policy  FAIL   run 1: tells the customer the window is 90 days" in out
    assert "extended from 30 days" in out  # why a plain says("30 days") check is not enough
