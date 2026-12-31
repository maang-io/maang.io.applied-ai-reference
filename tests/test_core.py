import pytest
from pydantic import BaseModel

from deskmate.llm import Usage, cosine, get_embedder, get_provider, user
from deskmate.llm.base import Provider
from deskmate.llm.fake import FakeProvider
from deskmate.llm.replay import RecordingMissing, ReplayProvider
from deskmate.models import catalog, cost_usd, resolve_model


class Triage(BaseModel):
    urgency: str
    product_area: str


def test_fake_provider_implements_the_interface():
    assert isinstance(FakeProvider(), Provider)


def test_fake_echoes_and_counts_tokens():
    result = FakeProvider().complete([user("hello there")])
    assert result.text == "echo: hello there"
    assert result.usage.input_tokens > 0 and result.usage.output_tokens > 0


def test_fake_stream_joins_to_the_completion_text():
    stream = FakeProvider(["one two three"]).stream([user("count")])
    pieces = list(stream)
    assert len(pieces) == 3
    assert "".join(pieces) == stream.completion.text == "one two three"


def test_a_stream_you_stop_reading_has_no_completion():
    stream = FakeProvider(["one two three"]).stream([user("count")])
    for seen, _piece in enumerate(stream, start=1):
        if seen == 2:
            break
    # The final result is built after the last piece. Stop early and there is none.
    assert stream.completion is None


def test_fake_structured_validates():
    llm = FakeProvider([{"urgency": "high", "product_area": "brakes"}])
    triage, completion = llm.structured([user("brakes failed")], Triage)
    assert triage.urgency == "high"
    assert completion.usage.output_tokens > 0


def test_registry_reads_the_environment(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "fake")
    assert get_provider().name == "fake"
    with pytest.raises(ValueError):
        get_provider("nope")


def test_every_default_model_has_a_price():
    for provider, entry in catalog()["providers"].items():
        model = resolve_model(provider)
        assert model in entry["models"], f"{provider} default {model} missing from models"
        assert cost_usd(provider, model, Usage(1000, 1000)) is not None


def test_model_resolution_order(monkeypatch):
    assert resolve_model("anthropic") == "claude-haiku-5-5"
    assert resolve_model("anthropic", "large") == "claude-opus-5-5"
    assert resolve_model("anthropic", "some-exact-name") == "some-exact-name"
    monkeypatch.setenv("LLM_MODEL", "medium")
    assert resolve_model("anthropic") == "claude-sonnet-5-5"


def test_cost_uses_the_cached_price_for_cached_tokens():
    full = cost_usd("anthropic", "claude-opus-5-5", Usage(1_000_000, 0))
    cached = cost_usd("anthropic", "claude-opus-5-5", Usage(1_000_000, 0, 1_000_000))
    assert full == pytest.approx(4.00)
    assert cached == pytest.approx(0.20)
    assert cost_usd("anthropic", "not-in-the-file", Usage(1, 1)) is None


def test_record_then_replay(tmp_path):
    inner = FakeProvider(
        ["recorded answer", "streamed answer here", {"urgency": "low", "product_area": "tyres"}]
    )
    rec = ReplayProvider(inner, tmp_path, "record")
    msgs = [user("q")]
    first = rec.complete(msgs, system="s")
    stream = rec.stream(msgs)
    chunks = list(stream)
    parsed, _ = rec.structured(msgs, Triage)

    play = ReplayProvider(FakeProvider(), tmp_path, "replay")  # inner is never called
    assert play.complete(msgs, system="s").text == first.text == "recorded answer"
    replayed = play.stream(msgs)
    assert list(replayed) == chunks
    assert replayed.completion.text == "streamed answer here"
    assert play.structured(msgs, Triage)[0] == parsed
    assert play.inner.calls == []


def test_replay_refuses_an_unrecorded_request(tmp_path):
    play = ReplayProvider(FakeProvider(), tmp_path, "replay")
    with pytest.raises(RecordingMissing):
        play.complete([user("never recorded")])


def test_replay_mode_needs_no_key(monkeypatch, tmp_path):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("DESKMATE_REPLAY", "replay")
    monkeypatch.setenv("DESKMATE_RECORDINGS", str(tmp_path))
    provider = get_provider("anthropic")
    assert provider.name == "anthropic"
    with pytest.raises(RecordingMissing):
        provider.complete([user("hi")])


def test_fake_embedder_ranks_shared_words_higher():
    e = get_embedder("fake")
    q, near, far = e.embed(
        ["how do I return a helmet", "return a helmet within 30 days", "battery charge time"]
    )
    assert cosine(q, near) > cosine(q, far)


def test_models_can_be_imported_before_the_llm_package():
    import subprocess
    import sys

    code = "from deskmate.models import resolve_model; print(resolve_model('fake'))"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.stdout.strip() == "fake-1", done.stderr
