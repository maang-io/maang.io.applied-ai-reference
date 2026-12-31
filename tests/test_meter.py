import json

import pytest
from pydantic import BaseModel

from deskmate.llm import Completion, Usage, user
from deskmate.llm.base import Provider, TokenCounter
from deskmate.llm.fake import FakeProvider
from deskmate.llm.replay import ReplayProvider
from deskmate.meter import BudgetExceeded, MeteredProvider
from deskmate.models import model_info
from deskmate.tokens import measure


class Triage(BaseModel):
    urgency: str
    product_area: str


def priced(input_tokens: int, output_tokens: int, cached: int = 0) -> Completion:
    """A scripted answer that carries a priced model, so the meter has a cost to add up."""
    return Completion(
        text="ok",
        model="claude-opus-5-5",
        provider="anthropic",
        usage=Usage(input_tokens, output_tokens, cached),
    )


def ticking_clock(step: float = 0.5):
    now = [0.0]

    def clock() -> float:
        now[0] += step
        return now[0]

    return clock


def test_meter_is_a_provider_and_a_token_counter():
    meter = MeteredProvider(FakeProvider())
    assert isinstance(meter, Provider) and isinstance(meter, TokenCounter)
    assert meter.name == "fake"


def test_complete_adds_a_row_with_tokens_cost_and_time():
    # Prices come from models.yml, so the test reads them from there too.
    info = model_info("anthropic", "claude-opus-5-5")
    meter = MeteredProvider(FakeProvider([priced(1000, 200)]), clock=ticking_clock())
    result = meter.complete([user("hi")])

    assert result.text == "ok"
    (row,) = meter.ledger
    assert (row.operation, row.model) == ("complete", "claude-opus-5-5")
    assert (row.input_tokens, row.output_tokens, row.cached_input_tokens) == (1000, 200, 0)
    assert row.cost_usd == pytest.approx((1000 * info["input"] + 200 * info["output"]) / 1e6)
    assert row.latency_s == pytest.approx(0.5)
    assert row.first_chunk_s is None


def test_cached_tokens_are_priced_at_the_cached_rate():
    info = model_info("anthropic", "claude-opus-5-5")
    meter = MeteredProvider(FakeProvider([priced(1000, 0, cached=800)]))
    meter.complete([user("hi")])
    expected = (200 * info["input"] + 800 * info["cached_input"]) / 1e6
    assert meter.ledger[0].cost_usd == pytest.approx(expected)


def test_stream_times_the_first_chunk_and_records_at_the_end():
    meter = MeteredProvider(FakeProvider(["one two three"]), clock=ticking_clock())
    stream = meter.stream([user("count")])
    assert meter.ledger == []  # nothing is known until the stream has been read

    assert "".join(stream) == "one two three"
    (row,) = meter.ledger
    assert row.operation == "stream"
    assert row.first_chunk_s == pytest.approx(0.5)
    assert row.latency_s == pytest.approx(1.0)
    assert row.first_chunk_s < row.latency_s
    assert stream.completion.text == "one two three"


def test_structured_is_metered():
    meter = MeteredProvider(FakeProvider([{"urgency": "high", "product_area": "brakes"}]))
    triage, _ = meter.structured([user("brakes failed")], Triage)
    assert triage.urgency == "high"
    assert meter.ledger[0].operation == "structured"
    assert meter.ledger[0].output_tokens > 0


def test_totals_add_up_and_flag_calls_without_a_price():
    unknown = Completion(text="x", model="not-in-the-file", provider="anthropic", usage=Usage(5, 5))
    meter = MeteredProvider(FakeProvider([priced(1000, 100), priced(2000, 300), unknown]))
    for _ in range(3):
        meter.complete([user("hi")])

    totals = meter.totals()
    assert (totals.calls, totals.input_tokens, totals.output_tokens) == (3, 3005, 405)
    assert totals.unpriced_calls == 1
    assert meter.ledger[2].cost_usd is None
    assert totals.cost_usd == pytest.approx(meter.ledger[0].cost_usd + meter.ledger[1].cost_usd)
    assert totals.cost_usd == pytest.approx(meter.spent_usd)


def test_call_over_budget_is_refused_before_it_is_sent():
    # Each scripted call costs 1,000,000 input tokens of the large model.
    one_call = model_info("anthropic", "claude-opus-5-5")["input"]
    inner = FakeProvider([priced(1_000_000, 0), priced(1_000_000, 0), priced(1_000_000, 0)])
    meter = MeteredProvider(inner, budget_usd=one_call * 1.5)

    meter.complete([user("first")])  # spent: 1 call, under the limit
    meter.complete([user("second")])  # started under the limit, finishes over it
    with pytest.raises(BudgetExceeded) as error:
        meter.complete([user("third")])

    assert len(inner.calls) == 2  # the third call never reached the provider
    assert len(meter.ledger) == 2
    assert error.value.spent == pytest.approx(one_call * 2)
    assert error.value.limit == pytest.approx(one_call * 1.5)
    assert "not sent" in str(error.value)


def test_budget_also_stops_stream_and_structured():
    meter = MeteredProvider(FakeProvider([priced(1_000_000, 0)]), budget_usd=0.000001)
    meter.complete([user("first")])
    with pytest.raises(BudgetExceeded):
        meter.stream([user("second")])
    with pytest.raises(BudgetExceeded):
        meter.structured([user("third")], Triage)
    assert len(meter.inner.calls) == 1


def test_no_budget_means_no_limit():
    meter = MeteredProvider(FakeProvider([priced(1_000_000, 1_000_000)] * 3))
    for _ in range(3):
        meter.complete([user("hi")])
    assert len(meter.ledger) == 3


def test_count_first_puts_the_count_in_the_row():
    meter = MeteredProvider(FakeProvider(), count_first=True)
    meter.complete([user("hello there, DeskMate")], system="be brief")
    row = meter.ledger[0]
    # The fake provider estimates both numbers the same way, so they agree.
    assert row.counted_input_tokens == row.input_tokens > 0


def test_count_first_refuses_a_call_whose_input_alone_passes_the_budget(monkeypatch):
    inner = FakeProvider()
    monkeypatch.setattr(inner, "name", "anthropic")  # so the count is priced from models.yml
    monkeypatch.setattr(inner, "count_tokens", lambda *a, **k: 1_000_000)
    price = model_info("anthropic", "claude-haiku-5-5")["input"]

    meter = MeteredProvider(inner, budget_usd=price / 2, count_first=True)
    with pytest.raises(BudgetExceeded) as error:
        meter.complete([user("a very long prompt")])
    assert inner.calls == []
    assert error.value.next_call == pytest.approx(price)


def test_count_first_is_skipped_when_the_provider_cannot_count(monkeypatch):
    inner = FakeProvider()

    def cannot(*args, **kwargs):
        raise NotImplementedError

    monkeypatch.setattr(inner, "count_tokens", cannot)
    meter = MeteredProvider(inner, count_first=True)
    meter.complete([user("hi")])
    assert meter.ledger[0].counted_input_tokens is None


def test_ledger_file_gets_one_json_line_per_call(tmp_path):
    path = tmp_path / "ledger.jsonl"
    meter = MeteredProvider(FakeProvider([priced(10, 2), "streamed text"]), ledger_path=path)
    meter.complete([user("a")])
    list(meter.stream([user("b")]))

    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [r["operation"] for r in rows] == ["complete", "stream"]
    assert rows[0]["input_tokens"] == 10 and rows[0]["cost_usd"] > 0
    assert rows[1]["first_chunk_s"] is not None


def test_table_lists_every_call_and_the_totals():
    meter = MeteredProvider(FakeProvider([priced(1000, 200)]), budget_usd=1.0)
    meter.complete([user("hi")])
    table = meter.table()
    assert "claude-opus-5-5" in table
    assert "tokens  1000 in, 200 out" in table
    assert "budget  $1.000000" in table


def test_fake_count_is_a_rough_estimate():
    chars, words, tokens = measure(FakeProvider(), "How do I start a return?")
    assert (chars, words, tokens) == (24, 6, 6)


def test_replay_records_and_replays_a_token_count(tmp_path):
    rec = ReplayProvider(FakeProvider(), tmp_path, "record")
    counted = rec.count_tokens([user("hello there")], system="s")
    play = ReplayProvider(FakeProvider(), tmp_path, "replay")
    assert play.count_tokens([user("hello there")], system="s") == counted


# ---- the recorded run: one real run of `python -m deskmate.meter`, replayed with no key

RECORDED_TOKENS = (8811, 777)  # input, output: the five built-in questions, 2026-12-30
RECORDED_COST = 0.0012696  # at the prices in models.yml on that date
BUDGET_PER_QUESTION_USD = 0.0005


@pytest.fixture
def replayed_meter(monkeypatch):
    from deskmate.assistant import system_prompt
    from deskmate.llm import get_provider
    from deskmate.meter import QUESTIONS

    monkeypatch.setenv("DESKMATE_REPLAY", "replay")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    def run(**options) -> MeteredProvider:
        meter = MeteredProvider(get_provider("anthropic"), count_first=True, **options)
        for question in QUESTIONS:
            meter.complete([user(question)], system=system_prompt(), max_tokens=2000)
        return meter

    return run


def test_recorded_run_replays_with_the_same_tokens_and_cost(replayed_meter):
    meter = replayed_meter()
    totals = meter.totals()
    assert totals.calls == 5
    assert (totals.input_tokens, totals.output_tokens) == RECORDED_TOKENS
    assert totals.cost_usd == pytest.approx(RECORDED_COST, abs=1e-9)
    # The count made before sending matches what the provider then billed as input.
    assert all(c.counted_input_tokens == c.input_tokens for c in meter.ledger)


def test_recorded_run_stays_within_the_budget_per_question(replayed_meter):
    """The cost check to keep in CI: it fails when a DeskMate answer costs more than this."""
    meter = replayed_meter()
    for call in meter.ledger:
        assert call.cost_usd <= BUDGET_PER_QUESTION_USD, call


def test_recorded_run_stops_when_the_budget_runs_out(replayed_meter):
    with pytest.raises(BudgetExceeded):
        replayed_meter(budget_usd=RECORDED_COST / 2)


def test_recorded_stream_run_replays_with_a_first_chunk_time(monkeypatch):
    from deskmate.assistant import system_prompt
    from deskmate.llm import get_provider
    from deskmate.meter import QUESTIONS

    monkeypatch.setenv("DESKMATE_REPLAY", "replay")
    meter = MeteredProvider(get_provider("anthropic"))
    for question in QUESTIONS:
        assert "".join(meter.stream([user(question)], system=system_prompt(), max_tokens=2000))

    totals = meter.totals()
    # Same questions as the run above, asked again: the input is identical, the output is not.
    assert (totals.input_tokens, totals.output_tokens) == (8811, 919)
    assert all(c.first_chunk_s is not None for c in meter.ledger)
