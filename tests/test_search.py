"""Semantic search: splitting, the SQLite index, ranking and the ten-question comparison.

Everything here runs offline. The fake embedder builds real indexes in a temp folder, and
the saved index in data/search/ replays the local model's vectors. Only the last test
loads the real model, and it is skipped when the model is not on this machine.
"""

import sys

import numpy as np
import pytest

from deskmate import search
from deskmate.llm import cosine, get_embedder
from deskmate.llm.embeddings import FakeEmbedder, LocalEmbedder
from deskmate.models import catalog
from deskmate.search import (
    SAVED_INDEX,
    Passage,
    SearchError,
    build_index,
    compare,
    cosine_scores,
    embedding_rank,
    keyword_rank,
    load_passages,
    load_questions,
    open_index,
    question_vector,
    split_passages,
)


def test_split_makes_one_passage_per_paragraph_and_per_list_item():
    markdown = (
        "# Title\n\nFirst paragraph,\nstill the first.\n\n"
        "- **Bold:** one\n- two\n\n1. step one\n2. step two\n\nLast."
    )
    passages = split_passages(markdown, "doc")
    assert [p.text for p in passages] == [
        "First paragraph, still the first.",
        "Bold: one",
        "two",
        "step one",
        "step two",
        "Last.",
    ]
    assert passages[0].id == "doc#1" and passages[-1].id == "doc#6"


def test_the_help_centre_splits_into_41_passages():
    passages = load_passages()
    assert len(passages) == 41
    assert len({p.id for p in passages}) == 41
    assert len({p.doc for p in passages}) == 6


def test_an_index_round_trips_through_sqlite(tmp_path):
    path = tmp_path / "index.sqlite"
    assert build_index(path, FakeEmbedder(), questions=["How do I start a return?"]) == 41
    index = open_index(path)
    assert (index.provider, index.model, index.dimensions) == ("fake", "fake-embed-1", 256)
    assert index.matrix.shape == (41, 256) and index.matrix.dtype == np.float32
    assert [p.id for p in index.passages] == [p.id for p in load_passages()]
    stored = index.questions["How do I start a return?"]
    fresh = FakeEmbedder().embed(["How do I start a return?"])[0]
    assert np.allclose(stored, fresh, atol=1e-6)


def test_building_again_replaces_the_file(tmp_path):
    path = tmp_path / "index.sqlite"
    passages = [Passage("a#1", "a", "one two"), Passage("a#2", "a", "three four")]
    build_index(path, FakeEmbedder(), passages)
    build_index(path, FakeEmbedder(), passages[:1])
    assert len(open_index(path).passages) == 1


def test_a_missing_index_says_how_to_build_one(tmp_path):
    with pytest.raises(SearchError, match="search build"):
        open_index(tmp_path / "nothing.sqlite")


def test_cosine_scores_agree_with_the_plain_python_cosine():
    rng = np.random.default_rng(1)
    matrix, vector = rng.normal(size=(5, 8)), rng.normal(size=8)
    scores = cosine_scores(matrix, vector)
    for row, score in zip(matrix, scores, strict=True):
        assert score == pytest.approx(cosine(row.tolist(), vector.tolist()))
    assert cosine_scores(np.zeros((1, 8)), vector)[0] == 0.0


def test_fake_embeddings_find_a_passage_that_shares_the_words(tmp_path):
    build_index(tmp_path / "i.sqlite", FakeEmbedder())
    index = open_index(tmp_path / "i.sqlite")
    ranked = embedding_rank(index, "How long does standard shipping take?")
    assert ranked[0][0].id == "shipping#2"
    assert len(ranked) == 41
    assert ranked[0][1] >= ranked[1][1] >= ranked[-1][1]


def test_keyword_search_matches_exact_words_only():
    passages = [
        Passage("r#1", "r", "Refunds go back to the original payment method."),
        Passage("r#2", "r", "A refund is sent after we receive the item."),
        Passage("s#1", "s", "Standard shipping takes 5 to 7 business days."),
    ]
    assert [p.id for p, _ in keyword_rank(passages, "refund")] == ["r#2"]  # not "Refunds"
    assert [p.id for p, _ in keyword_rank(passages, "money back")] == ["r#1"]  # only "back"
    assert keyword_rank(passages, "bicycle") == []


def test_the_ten_questions_point_at_real_passages():
    questions = load_questions()
    ids = {p.id for p in load_passages()}
    assert len(questions) == 10
    assert [q.kind for q in questions].count("shared") == 5
    assert [q.kind for q in questions].count("paraphrase") == 5
    assert all(q.passage in ids for q in questions)


def test_the_saved_index_matches_the_articles_and_the_catalogue():
    index = open_index(SAVED_INDEX)
    assert index.provider == "local"
    assert index.model == catalog()["embeddings"]["local"]["model"]
    assert index.dimensions == 384
    assert index.passages == load_passages()  # fails when an article changes: build it again
    assert set(index.questions) == {q.text for q in load_questions()}


def test_the_saved_index_replays_the_comparison_without_a_model(monkeypatch):
    def no_model(*args, **kwargs):
        raise AssertionError("the replay must not load an embedding model")

    monkeypatch.setattr(search, "get_embedder", no_model)
    result = compare([open_index(SAVED_INDEX)])

    assert result.hits("local", 1) == (8, 10) and result.hits("local", 3) == (8, 10)
    assert result.hits("keyword", 1) == (6, 10) and result.hits("keyword", 3) == (7, 10)
    assert result.hits("keyword", 1, "paraphrase") == (1, 5)
    assert result.hits("local", 1, "paraphrase") == (4, 5)
    by_id = dict(zip([q.id for q in result.questions], result.ranks["local"], strict=True))
    assert by_id["Q03"] == 7 and by_id["Q10"] == 6  # the two that keyword search wins
    by_id = dict(zip([q.id for q in result.questions], result.ranks["keyword"], strict=True))
    assert by_id["Q09"] is None  # no word in common with the right passage
    assert "Q03" in result.misses() and "top 1, paraphrase" in result.table()


def test_fake_and_keyword_columns_side_by_side(tmp_path):
    build_index(tmp_path / "f.sqlite", FakeEmbedder(), questions=[q.text for q in load_questions()])
    result = compare([open_index(SAVED_INDEX), open_index(tmp_path / "f.sqlite")])
    assert list(result.ranks) == ["keyword", "local", "fake"]
    assert result.hits("fake", 1) == (5, 10)
    assert result.hits("fake", 1, "paraphrase") == (0, 5)


def test_a_new_question_needs_the_model_that_built_the_index():
    index = open_index(SAVED_INDEX)
    with pytest.raises(SearchError, match="same model"):
        question_vector(index, "a question that was never stored", FakeEmbedder())


def test_the_command_line_replays_the_saved_index(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["search", "compare", "--db", str(SAVED_INDEX)])
    search.main()
    out = capsys.readouterr().out
    assert "in the top 1" in out and "8/10" in out and "6/10" in out

    monkeypatch.setattr(
        sys, "argv", ["search", "ask", "When will I get my money back?", "--db", str(SAVED_INDEX)]
    )
    search.main()
    out = capsys.readouterr().out
    assert out.index("returns#6") < out.index("by keyword")  # first by embedding


def test_build_from_the_command_line_with_the_fake_embedder(monkeypatch, capsys, tmp_path):
    monkeypatch.setenv("EMBED_PROVIDER", "fake")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["search", "build"])
    search.main()
    assert (tmp_path / "helpdocs-fake.sqlite").exists()
    assert "embedded 41 passages with fake" in capsys.readouterr().out


def test_the_local_embedder_says_how_to_install_its_library(monkeypatch):
    monkeypatch.setitem(sys.modules, "fastembed", None)  # makes the import fail
    with pytest.raises(RuntimeError, match="uv sync --group local-embed"):
        get_embedder("local")


def test_an_unknown_embedder_is_refused():
    with pytest.raises(ValueError, match="'openai', 'local' or 'fake'"):
        get_embedder("nope")


def test_the_local_model_agrees_with_the_saved_vectors():
    """Loads the real model. Skipped when fastembed or the model file is not on this machine."""
    pytest.importorskip("fastembed")
    try:
        embedder = LocalEmbedder(local_files_only=True)  # never downloads
    except Exception as error:  # the library raises its own error types
        pytest.skip(f"the local embedding model is not downloaded: {type(error).__name__}")

    index = open_index(SAVED_INDEX)
    question = load_questions()[5].text
    fresh = np.asarray(embedder.embed([question])[0], dtype=np.float32)
    assert fresh.shape == (384,)
    assert float(cosine_scores(index.questions[question][None, :], fresh)[0]) > 0.999

    refund, money_back, pedal = embedder.embed(["refund", "money back", "left pedal"])
    assert cosine(refund, money_back) > cosine(refund, pedal)
