"""Building RAG: the corpus, chunking, the index, the searches, the answer and its graders.

Everything here runs offline. The fake embedder builds real indexes, the file of saved
vectors (data/rag/cache-local.sqlite) replays the local model, and recordings/ replays the
chat model. No test loads a model or calls an API.
"""

import sys

import pytest

from deskmate.assistant import HELPDOCS
from deskmate.evals import stats
from deskmate.evals.graders import Grade
from deskmate.llm.embeddings import FakeEmbedder
from deskmate.llm.fake import FakeProvider
from deskmate.llm.rerank import FakeReranker, get_reranker
from deskmate.models import catalog
from deskmate.prompts import load_prompt
from deskmate.rag import __main__ as cli
from deskmate.rag import lab
from deskmate.rag.answer import ABSTAIN_TEXT, Reply, answer, format_passage, stuffed
from deskmate.rag.chunking import Chunk, Chunking, parse_blocks, split_block
from deskmate.rag.corpus import HELPDOCS_V2, as_one_prompt, load_corpus, parse_article
from deskmate.rag.grounding import (
    calibration,
    citation_check,
    correct,
    faithful,
    faithfulness_judge,
    load_labelled_answers,
)
from deskmate.rag.index import (
    Cache,
    CachedEmbedder,
    CachedReranker,
    build,
    open_store,
    saved_cache,
    sync,
)
from deskmate.rag.questions import (
    Evidence,
    Question,
    contains,
    evaluate,
    load_questions,
    need_ranks,
    normalise,
    recall_at,
    reciprocal_rank,
)
from deskmate.rag.retrieve import (
    Hit,
    LLMReranker,
    Retrieval,
    Retriever,
    fuse,
    keyword_search,
    rerank,
)
from deskmate.search import SearchError

RUNS = HELPDOCS_V2.parent / "rag" / "runs"


class NoModel:
    """An embedder or reranker that must not be used: the saved file has to be enough."""

    name = "local"

    def embed(self, texts):
        raise AssertionError(f"the model was asked to embed {len(texts)} texts")

    def score(self, query, texts):
        raise AssertionError(f"the model was asked to score {len(texts)} texts")


def saved_embedder():
    return CachedEmbedder("local", Cache(saved_cache("local")), inner=NoModel())


def saved_reranker():
    return CachedReranker("local", Cache(saved_cache("local")), inner=NoModel())


class Counting:
    """A fake embedder that remembers how many texts it was given in each call."""

    name = "fake"

    def __init__(self):
        self.calls: list[int] = []
        self._inner = FakeEmbedder()

    def embed(self, texts):
        self.calls.append(len(texts))
        return self._inner.embed(texts)


def run_cli(monkeypatch, capsys, *argv):
    monkeypatch.setattr(sys, "argv", ["deskmate.rag", *argv])
    cli.main()
    return capsys.readouterr().out


def replay(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("DESKMATE_REPLAY", "replay")
    monkeypatch.setenv("DESKMATE_RECORDINGS", str(HELPDOCS_V2.parents[1] / "recordings"))
    monkeypatch.setenv("EMBED_PROVIDER", "local")


# -- the corpus ------------------------------------------------------------------


def test_the_corpus_has_67_articles_and_keeps_the_first_six_word_for_word():
    articles = load_corpus()
    assert len(articles) == 67
    assert len({a.doc for a in articles}) == 67
    for path in HELPDOCS.glob("*.md"):
        assert (HELPDOCS_V2 / path.name).read_text() == path.read_text(), path.name


def test_every_new_article_has_a_title_and_a_date():
    originals = {p.stem for p in HELPDOCS.glob("*.md")}
    for article in load_corpus():
        assert article.title != article.doc
        assert bool(article.updated) == (article.doc not in originals), article.doc


def test_an_articles_hash_changes_with_its_text():
    a = parse_article("# T\n\nLast updated: 2026-01-02\n\nBody.", "t")
    b = parse_article("# T\n\nLast updated: 2026-01-02\n\nBody!", "t")
    assert (a.title, a.updated) == ("T", "2026-01-02")
    assert a.hash != b.hash and a.hash == parse_article(a.text, "t").hash


def test_the_whole_corpus_as_one_prompt():
    text = as_one_prompt(load_corpus())
    assert text.count("<article name=") == 67
    assert FakeProvider().count_tokens([], system=text) == len(text) // 4


# -- chunking --------------------------------------------------------------------

ARTICLE = parse_article(
    "# Store: Test\n\nLast updated: 2026-06-01\n\nIntro line here.\n\n"
    "## Hours\n\nOpen ten to six every day of the week.\n\n"
    "## Prices\n\n| Job | Price |\n|---|---|\n| Tune | $79 |\n| Bleed | $40 |\n| True | $25 |\n\n"
    "- first item\n- second item\n",
    "store-test",
)


def test_fixed_chunks_cut_every_n_words_and_repeat_the_overlap():
    plain = Chunking("fixed", 10).split(ARTICLE)
    assert [c.words for c in plain][:-1] == [10] * (len(plain) - 1)
    assert " ".join(c.text for c in plain).split() == ARTICLE.text.split()
    assert all(c.title == "" and c.context == "" and c.indexed == c.text for c in plain)

    overlapping = Chunking("fixed", 10, 4).split(ARTICLE)
    first, second = overlapping[0].text.split(), overlapping[1].text.split()
    assert first[-4:] == second[:4]
    assert overlapping[-1].text.split()[-1] == ARTICLE.text.split()[-1]
    assert [c.id for c in overlapping][:2] == ["store-test#1", "store-test#2"]


def test_section_chunks_cut_at_headings_and_keep_the_heading_in_the_text():
    chunks = Chunking("sections", 12).split(ARTICLE)
    assert (
        chunks[0].text == "Intro line here.\n\n## Hours\n\nOpen ten to six every day of the week."
    )
    assert all(c.title == "" for c in chunks)
    assert "# Store: Test" not in "".join(c.text for c in chunks)  # the title is not in any chunk


def test_titled_chunks_carry_the_title_the_section_and_the_date():
    chunks = Chunking("titled", 12).split(ARTICLE)
    assert chunks[0].text == "Intro line here.\n\nOpen ten to six every day of the week."
    assert chunks[0].context == "Store: Test > Hours (updated 2026-06-01)"
    assert chunks[0].indexed.startswith("Store: Test > Hours (updated 2026-06-01)\nIntro")
    assert chunks[-1].section == "Prices"
    assert [c.text for c in chunks] != [c.indexed for c in chunks]


def test_a_long_table_is_cut_between_rows_and_every_piece_keeps_the_header():
    (table,) = [b for b in parse_blocks(ARTICLE.text) if b.kind == "table"]
    pieces = split_block(table, 12)
    assert len(pieces) > 1
    assert all(p.lines[:2] == ["| Job | Price |", "|---|---|"] for p in pieces)
    assert [row for p in pieces for row in p.lines[2:]] == table.lines[2:]


def test_no_text_is_lost_by_the_section_strategies():
    for article in load_corpus():
        body = [b.text for b in parse_blocks(article.text)]
        for size in (50, 100, 200):
            chunks = Chunking("titled", size).split(article)
            words = "\n".join(c.text for c in chunks).split()
            # Only a table's header row may appear more than once.
            assert set(words) == set("\n".join(body).split())
            assert len(words) >= len("\n".join(body).split())


def test_chunk_counts_of_the_grid():
    articles = load_corpus()
    counts = {c.label: len(c.split_all(articles)) for c in cli.GRID}
    assert counts["fixed-50"] == 246 and counts["fixed-50-o10"] == 287
    assert counts["titled-100"] == counts["sections-100"] == 142
    assert counts["titled-200"] == 72


def test_chunking_labels_parse_and_bad_ones_are_refused():
    assert cli.parse_chunking("titled-100") == Chunking("titled", 100)
    assert cli.parse_chunking("fixed-100-o20") == Chunking("fixed", 100, 20)
    assert Chunking("fixed", 100, 20).label == "fixed-100-o20"
    for bad in ("titled", "big-100", "fixed-100-20", "fixed-10-o10"):
        with pytest.raises((ValueError, SystemExit, Exception)):
            cli.parse_chunking(bad)


# -- the questions and the measures ----------------------------------------------


def test_the_question_file():
    questions = load_questions()
    assert len(questions) == 48 and len({q.id for q in questions}) == 48
    assert [q.split for q in questions].count("dev") == 35
    assert sum(q.answerable for q in load_questions(split="dev")) == 31
    assert sum(q.answerable for q in load_questions(split="heldout")) == 11
    kinds = {q.kind for q in questions}
    assert kinds == {"shared", "paraphrase", "exact", "twin", "newer", "multi", "none"}
    for kind in kinds:  # every kind is in both sets
        assert {q.split for q in questions if q.kind == kind} == {"dev", "heldout"}
    assert all((q.kind == "none") == (not q.answerable) for q in questions)
    assert all(len(q.gold) == 2 for q in questions if q.kind == "multi")


def test_every_piece_of_evidence_is_in_its_article_and_in_one_chunk_of_the_final_chunking():
    articles = {a.doc: a for a in load_corpus()}
    chunks = Chunking("titled", 100).split_all(list(articles.values()))
    for question in load_questions():
        for need in question.gold:
            for alt in need:
                assert normalise(alt.evidence) in normalise(articles[alt.doc].text), question.id
                assert any(contains(c, alt) for c in chunks), (question.id, alt)


def test_recall_and_reciprocal_rank():
    assert recall_at([1], 1) == 1.0 and recall_at([2], 1) == 0.0 and recall_at([None], 5) == 0.0
    assert recall_at([1, 7], 5) == 0.5 and recall_at([1, 4], 5) == 1.0
    assert reciprocal_rank([4, 2]) == 0.5 and reciprocal_rank([None]) == 0.0


def test_a_chunk_is_right_when_it_is_from_the_article_and_holds_the_quote():
    question = Question(
        "q",
        "multi",
        "dev",
        "?",
        gold=((Evidence("a", "ten  DAYS"),), (Evidence("b", "x"), Evidence("c", "y"))),
    )
    hits = [
        Hit(Chunk("z#1", "z", "ten days"), 1.0),  # the quote, but the wrong article
        Hit(Chunk("a#1", "a", "held for **ten days** only"), 0.9),
        Hit(Chunk("c#4", "c", "y"), 0.8),
    ]
    assert need_ranks(question, hits) == [2, 3]
    report = evaluate(lambda q: hits, [question, Question("n", "none", "dev", "?", gold=())])
    assert len(report.results) == 1  # the question with no gold is left out
    assert report.recall(5) == 1.0 and report.recall(1) == 0.0 and report.mrr == 0.5
    (row,) = report.rows()
    assert row["passed"] and row["grades"][0]["grader"] == "recall@5"


# -- the index -------------------------------------------------------------------


def test_sync_embeds_only_new_and_changed_articles(tmp_path):
    articles = load_corpus()[:8]
    chunking = Chunking("titled", 100)
    embedder = Counting()
    path = tmp_path / "index.sqlite"

    first = sync(path, articles, chunking, embedder)
    total = len(chunking.split_all(articles))
    assert (len(first.new), first.chunks_embedded, embedder.calls) == (8, total, [total])

    again = sync(path, articles, chunking, embedder)
    assert (again.unchanged, again.chunks_embedded, again.chunks_kept) == (8, 0, total)
    assert embedder.calls == [total]  # the embedder was not called at all

    edited = parse_article(articles[2].text.replace(".", "!", 1), articles[2].doc)
    changed = sync(path, articles[:2] + [edited] + articles[3:], chunking, embedder)
    own = len(chunking.split(edited))
    assert changed.changed == [edited.doc] and changed.unchanged == 7
    assert (changed.chunks_embedded, changed.chunks_deleted) == (own, own)
    assert embedder.calls == [total, own]
    assert "1 changed" in changed.text() and edited.doc in changed.text()

    removed = sync(path, articles[1:3] + articles[3:], chunking, embedder)
    assert removed.removed == [articles[0].doc] and removed.changed == [articles[2].doc]

    rebuilt = sync(path, articles, Chunking("titled", 50), embedder)
    assert rebuilt.rebuilt and len(rebuilt.new) == 8


def test_an_index_file_reads_back_what_was_built(tmp_path):
    articles = load_corpus()[:5]
    chunking = Chunking("titled", 50)
    sync(tmp_path / "i.sqlite", articles, chunking, FakeEmbedder())
    stored = open_store(tmp_path / "i.sqlite")
    memory = build(articles, chunking, FakeEmbedder())
    assert stored.chunks == memory.chunks
    assert (stored.matrix == memory.matrix).all()
    assert (stored.provider, stored.chunking) == ("fake", "titled-50")
    with pytest.raises(SearchError, match="no index"):
        open_store(tmp_path / "missing.sqlite")


def test_the_cache_answers_without_the_model_and_says_when_it_cannot(tmp_path):
    cache = Cache(tmp_path / "c.sqlite", write=True)
    writer = CachedEmbedder("fake", cache)
    vectors = writer.embed(["one two", "three"])
    assert (writer.computed, writer.from_cache) == (2, 0)

    reader = CachedEmbedder("fake", Cache(tmp_path / "c.sqlite"), inner=NoModel())
    assert reader.embed(["three", "one two"]) == [
        pytest.approx(vectors[1]),
        pytest.approx(vectors[0]),
    ]
    assert (reader.computed, reader.from_cache) == (0, 2)
    with pytest.raises(AssertionError, match="asked to embed 1"):
        reader.embed(["one two", "new text"])

    scores = CachedReranker("fake", cache).score("one", ["one two", "three"])
    assert CachedReranker("fake", Cache(tmp_path / "c.sqlite"), inner=NoModel()).score(
        "one", ["three", "one two"]
    ) == [scores[1], scores[0]]

    broken = CachedEmbedder("no-such-embedder", Cache(tmp_path / "c.sqlite"))
    with pytest.raises(SearchError, match="not in the saved vectors"):
        broken.embed(["anything"])


# -- the searches ----------------------------------------------------------------


def test_rrf_rewards_a_chunk_that_both_lists_rank_well():
    a, b, c = (Chunk(f"d#{i}", "d", f"text {i}") for i in (1, 2, 3))
    first = [Hit(a, 9.0), Hit(b, 5.0), Hit(c, 1.0)]
    second = [Hit(b, 0.9), Hit(c, 0.8), Hit(a, 0.1)]
    fused = fuse([first, second])
    assert [h.chunk.id for h in fused] == ["d#2", "d#1", "d#3"]
    assert fused[0].score == pytest.approx(1 / 62 + 1 / 61)


def test_rerank_orders_the_hits_again():
    hits = [
        Hit(Chunk("d#1", "d", "about shipping"), 3.0),
        Hit(Chunk("d#2", "d", "pedal thread"), 1.0),
    ]
    again = rerank(FakeReranker(), "which pedal thread", hits)
    assert [h.chunk.id for h in again] == ["d#2", "d#1"]
    assert rerank(FakeReranker(), "q", []) == []


def test_the_chat_model_as_reranker_reads_one_call_per_question():
    llm = FakeProvider([{"order": [3, 1, 3, 9]}])
    scores = LLMReranker(llm).score("q", ["a", "b", "c"])
    assert scores[2] > scores[0] > scores[1]  # listed first, listed second, not listed
    assert len(llm.calls) == 1 and '<passage number="2">' in llm.calls[0]["messages"][0].content


def test_keyword_search_finds_the_pedal_and_needs_no_embedder():
    index = build(load_corpus(), Chunking("titled", 100), FakeEmbedder(8))
    hits = keyword_search(index, "Which pedal has a reverse thread?")
    assert hits[0].chunk.id == "assembly#1"
    retriever = Retriever(index, None, Retrieval("keyword"))
    assert retriever.search("Which pedal has a reverse thread?", k=1)[0].chunk.doc == "assembly"
    with pytest.raises(ValueError, match="needs a reranker"):
        Retriever(index, None, Retrieval("keyword", rerank="local")).search("pedal")
    with pytest.raises(ValueError, match="unknown method"):
        Retrieval("magic")


def test_rerankers_are_named_in_models_yml():
    assert catalog()["rerankers"]["local"]["model"]
    assert get_reranker("fake").score("a b", ["a", "c"]) == [0.5, 0.0]
    with pytest.raises(ValueError, match="unknown reranker"):
        get_reranker("nope")


# -- the saved vectors: the retrieval eval with no model on the machine -----------


@pytest.mark.parametrize(
    ("chunking", "retrieval", "split", "recall1", "recall5", "mrr"),
    [
        (Chunking("fixed", 50), Retrieval("vector"), "dev", 0.58, 0.84, 0.72),
        (Chunking("titled", 100), Retrieval("vector"), "dev", 0.77, 0.95, 0.90),
        (Chunking("titled", 100), Retrieval("keyword"), "dev", 0.56, 0.85, 0.77),
        (Chunking("titled", 100), Retrieval("hybrid"), "dev", 0.69, 0.97, 0.87),
        (Chunking("titled", 100), Retrieval("hybrid", rerank="local"), "dev", 0.82, 0.95, 0.94),
        (Chunking("fixed", 50), Retrieval("vector"), "heldout", 0.36, 0.50, 0.45),
        (Chunking("titled", 100), Retrieval("hybrid", rerank="local"), "heldout", 0.82, 1.0, 0.89),
    ],
)
def test_the_retrieval_numbers_from_the_saved_vectors(
    chunking, retrieval, split, recall1, recall5, mrr
):
    """The numbers the lessons quote. If a chunker or an article changes, they change too:
    fill the file again (see data/rag/README.md) and update the lessons."""
    embedder = saved_embedder()
    index = build(load_corpus(), chunking, embedder)
    retriever = Retriever(index, embedder, retrieval, saved_reranker())
    report = evaluate(lambda q: retriever.search(q, k=20), load_questions(split=split))
    assert round(report.recall(1), 2) == recall1
    assert round(report.recall(5), 2) == recall5
    assert round(report.mrr, 2) == mrr


def test_every_chunking_of_the_grid_is_in_the_saved_vectors():
    embedder = saved_embedder()
    articles = load_corpus()
    for chunking in cli.GRID:
        build(articles, chunking, embedder)
    embedder.embed([q.question for q in load_questions()])
    assert embedder.computed == 0


def test_the_saved_retrieval_runs_compare_with_the_stats_module():
    start = stats.load_run(RUNS / "retrieval-start-dev.jsonl")
    chunks = stats.load_run(RUNS / "retrieval-chunks-dev.jsonl")
    result = stats.paired(
        lab.question_scores([start], "recall@5"), lab.question_scores([chunks], "recall@5")
    )
    assert (len(result.better), len(result.worse), result.cases) == (5, 1, 31)
    assert round(result.p_value, 3) == 0.219
    text = lab.compare([start], [chunks], "recall@5")
    assert "difference (B - A) +11.3 points" in text and "shared-08" in text


# -- the answer ------------------------------------------------------------------

PASSAGES = [
    Chunk("store-portland#2", "store-portland", "Held for 10 days.", "Kestrel store: Portland"),
    Chunk("returns#1", "returns", "You can return most items within 30 days of delivery."),
]


def test_a_passage_shows_its_id_and_its_metadata_line():
    assert format_passage(PASSAGES[0]) == (
        '<passage id="store-portland#2">\nKestrel store: Portland\nHeld for 10 days.\n</passage>'
    )
    assert format_passage(PASSAGES[1]).splitlines()[1].startswith("You can return")


def test_the_rag_prompts_have_one_field_and_the_judge_prompt_none():
    assert load_prompt("rag", "loose").fields == ["passages"]
    assert load_prompt("rag", "v1").fields == ["passages"]
    assert ABSTAIN_TEXT in load_prompt("rag", "v1").text
    assert load_prompt("judge", "faithful-v1").fields == []


def test_answer_sends_the_passages_and_returns_the_three_fields():
    llm = FakeProvider()
    llm.name = "scripted"  # any name but "fake": the structured path
    llm.script.append({"answer": "10 days.", "citations": ["[store-portland#2]"], "abstain": False})
    reply = answer(llm, "How long?", [Hit(c, 1.0) for c in PASSAGES], prompt="rag/v1")
    assert (reply.answer, reply.citations, reply.abstain) == (
        "10 days.",
        ["store-portland#2"],
        False,
    )
    assert [c.id for c in reply.cited()] == ["store-portland#2"]
    call = llm.calls[0]
    assert call["op"] == "structured" and '<passage id="returns#1">' in call["system"]
    assert call["messages"][0].content == "How long?"


def test_with_nothing_retrieved_no_model_is_called():
    llm = FakeProvider()
    reply = answer(llm, "anything", [])
    assert reply.abstain and reply.answer == ABSTAIN_TEXT and reply.completion is None
    assert llm.calls == []


def test_the_fake_provider_quotes_the_first_passage_and_cites_it():
    llm = FakeProvider()
    reply = answer(llm, "How long?", PASSAGES)
    assert reply.answer == "Held for 10 days." and reply.citations == ["store-portland#2"]
    assert llm.calls[0]["op"] == "complete" and reply.completion.usage.input_tokens > 0
    assert citation_check(reply).passed


def test_stuffed_puts_every_article_in_the_prompt():
    llm = FakeProvider()
    reply = stuffed(llm, "q", load_corpus())
    assert len(reply.retrieved) == 67 and reply.citations == ["accessories-compatibility"]
    assert llm.calls[0]["system"].count("<passage id=") == 67


# -- the graders -----------------------------------------------------------------


def reply_of(answer_text, citations, abstain=False):
    return Reply(answer_text, citations, abstain, PASSAGES, None)


def test_the_citation_check():
    assert citation_check(reply_of("10 days.", ["store-portland#2"])).passed
    nothing = citation_check(reply_of("10 days.", []))
    assert not nothing.passed and "without citing" in nothing.reason
    invented = citation_check(reply_of("10 days.", ["store-portland#2", "store-denver#1"]))
    assert not invented.passed and "store-denver#1" in invented.reason
    assert citation_check(reply_of(ABSTAIN_TEXT, [], abstain=True)).passed
    assert not citation_check(reply_of("I don't know, but...", ["returns#1"], abstain=True)).passed


def test_correct_reads_the_phrases_and_expects_a_decline_when_there_is_no_answer():
    question = Question(
        "t", "twin", "dev", "?", gold=((Evidence("store-portland", "10 days"),),),
        must_include=("10 days",), must_not_include=("7 days",),
    )  # fmt: skip
    assert correct(question, reply_of("It is held for 10 days.", ["x"])).passed
    assert not correct(question, reply_of("Denver 7 days, Portland 10 days.", ["x"])).passed
    assert not correct(question, reply_of(ABSTAIN_TEXT, [], abstain=True)).passed
    unanswerable = Question("n", "none", "dev", "?", gold=())
    assert correct(unanswerable, reply_of(ABSTAIN_TEXT, [], abstain=True)).passed
    assert not correct(unanswerable, reply_of("Yes we do.", ["x"])).passed


def test_faithful_judges_against_the_cited_passages_only():
    seen = []

    def judge(question, passages, answer_text):
        seen.append(passages)
        return Grade("faithful", True, "ok")

    assert faithful(reply_of(ABSTAIN_TEXT, [], abstain=True), "q", judge) is None
    uncited = faithful(reply_of("10 days.", ["made-up#1"]), "q", judge)
    assert not uncited.passed and seen == []  # nothing to check: no model call
    assert faithful(reply_of("10 days.", ["store-portland#2"]), "q", judge).passed
    assert "store-portland#2" in seen[0] and "returns#1" not in seen[0]


def test_the_faithfulness_judge_sends_question_passages_and_answer():
    llm = FakeProvider([{"reasoning": "the passage says 10 days", "passed": True}])
    grade = faithfulness_judge(llm)("How long?", "<passage>10 days</passage>", "10 days.")
    assert grade == Grade("faithful", True, "the passage says 10 days")
    prompt = llm.calls[0]["messages"][0].content
    assert prompt.index("<question>") < prompt.index("<passages>") < prompt.index("<answer>")
    assert "every statement" in llm.calls[0]["system"]


def test_the_labelled_answers_and_their_passages():
    rows = load_labelled_answers()
    assert len(rows) == 32 and [r.label for r in rows].count("fail") == 15
    chunks = {c.id: c for c in Chunking("titled", 100).split_all(load_corpus())}
    for row in rows:  # each passage is a chunk of the final chunking, as the model sees it
        for passage in row.passages:
            assert passage["text"] == chunks[passage["id"]].indexed, row.id
    labelled = rows[0].as_labelled()
    assert labelled.criteria.startswith('<passage id="store-portland#') and labelled.good


def test_calibration_uses_the_tools_of_the_judge_lab():
    rows = load_labelled_answers()
    strict = calibration(lambda q, p, a: Grade("faithful", False, "no"), rows, name="fail all")
    table = strict.table()
    assert (table.both_fail, table.good_failed, table.agreement) == (15, 17, 15 / 32)
    assert "good answers failed  17 of 17" in strict.report()


# -- the lab ---------------------------------------------------------------------


def test_the_lab_configurations():
    assert set(lab.CONFIGS) == {"start", "chunks", "grounded", "final", "stuffed"}
    start, final = lab.CONFIGS["start"], lab.CONFIGS["final"]
    assert (start.chunking.label, start.retrieval.label, start.prompt) == (
        "fixed-50",
        "vector",
        "rag/loose",
    )
    assert final.describe() == (
        "final: chunks titled-100, search hybrid+rerank-local, top 5, prompt rag/v1"
    )
    assert lab.CONFIGS["stuffed"].stuffed


def test_a_fake_run_of_the_lab_grades_every_row():
    pipeline = lab.Pipeline.make(lab.CONFIGS["start"], FakeEmbedder())
    questions = load_questions(split="dev")
    rows = lab.run(pipeline, FakeProvider(), questions)
    assert len(rows) == 35 and all(len(r["retrieved"]) == 5 for r in rows)
    assert lab.tally(rows, "citations") == (35, 35)
    assert lab.tally(rows, "recall@5")[1] == 31 and lab.tally(rows, "declined-should")[1] == 4
    assert lab.tally(rows, "faithful") == (0, 0)  # no judge ran
    text = lab.summary(rows)
    assert "questions  35  (31 the help centre answers, 4 it does not)" in text
    assert "faithful" not in text and "citation check        35/35" in text


def row(question_id, *, abstain=False, faithful_=None, correct_=True, answerable=True, recall=1.0):
    grades = [{"grader": "citations", "passed": True, "reason": ""}]
    grades.append({"grader": "correct", "passed": correct_, "reason": ""})
    if faithful_ is not None:
        grades.append({"grader": "faithful", "passed": faithful_, "reason": ""})
    return {
        "id": question_id, "kind": "k", "question": "?", "answerable": answerable, "answer": "a",
        "abstain": abstain, "citations": [], "retrieved": [],
        "recall@5": recall if answerable else None,
        "passed": all(g["passed"] for g in grades), "grades": grades,
        "input_tokens": 100, "output_tokens": 10, "cost_usd": 0.001, "latency_s": 1.0,
    }  # fmt: skip


def test_each_measure_counts_only_the_rows_it_applies_to():
    rows = [
        row("a", faithful_=True),
        row("b", faithful_=False, correct_=False, recall=0.0),
        row("c", abstain=True, correct_=False),  # over-refusal
        row("n", abstain=True, answerable=False),
    ]
    assert lab.tally(rows, "faithful") == (1, 2)  # of the two answers given
    assert lab.tally(rows, "recall@5") == (2.0, 3)
    assert lab.tally(rows, "declined-should") == (1, 1)
    assert lab.tally(rows, "declined-should-not") == (1, 3)
    assert lab.tally(rows, "correct") == (2, 4)
    text = lab.runs_summary([rows, rows])
    assert "faithful" in text and "50.0%" in text and "per answer, over 8 model calls" in text
    with pytest.raises(ValueError, match="unknown metric"):
        lab.metric(rows[0], "speed")


def test_compare_pairs_the_questions_and_shows_each_runs_rate():
    a = [[row("a", faithful_=False), row("b", faithful_=True), row("c", abstain=True)]] * 2
    b = [[row("a", faithful_=True), row("b", faithful_=True), row("c", faithful_=True)]]
    text = lab.compare(a, b, "faithful")
    assert "A  2 run(s): 50.0%  50.0%" in text and "B  1 run(s): 100.0%" in text
    assert "questions compared  2" in text  # "c" was never answered by A
    assert "B better            1" in text and "sign test           p = 1.000" in text


# -- the command line, offline ---------------------------------------------------


def test_cli_corpus_chunks_and_grid_run_with_the_fake_providers(monkeypatch, capsys):
    monkeypatch.setenv("EMBED_PROVIDER", "fake")
    monkeypatch.setenv("LLM_PROVIDER", "fake")
    out = run_cli(monkeypatch, capsys, "corpus", "--tokens")
    assert "articles  67" in out and "an estimate: four characters per token" in out
    out = run_cli(
        monkeypatch, capsys, "chunks", "--chunking", "fixed-50", "--doc", "store-portland"
    )
    assert "--- store-portland#3" in out and "fixed-50: 3 chunks from 1 article(s)" in out
    out = run_cli(monkeypatch, capsys, "grid")
    assert "search     vector, embedder fake" in out and "titled-200" in out
    out = run_cli(monkeypatch, capsys, "stages")
    assert "hybrid+rerank-fake" in out
    out = run_cli(monkeypatch, capsys, "ask", "Which pedal has a reverse thread?")
    assert "the fake provider wrote no answer" in out
    out = run_cli(monkeypatch, capsys, "lab", "--config", "start")
    assert "fake provider: each answer is the first passage quoted back" in out
    out = run_cli(monkeypatch, capsys, "calibrate", "--baseline", "pass")
    assert "bad answers passed   15 of 15" in out
    with pytest.raises(SystemExit, match="a judge needs a real provider"):
        run_cli(monkeypatch, capsys, "calibrate")


def test_cli_index_reports_what_it_embedded(monkeypatch, capsys, tmp_path):
    monkeypatch.setenv("EMBED_PROVIDER", "fake")
    docs = tmp_path / "docs"
    docs.mkdir()
    for path in sorted(HELPDOCS_V2.glob("store-*.md")):
        (docs / path.name).write_text(path.read_text())
    args = ("index", "--docs", str(docs), "--db", str(tmp_path / "i.sqlite"))
    assert "articles  3 new, 0 changed, 0 removed, 0 unchanged" in run_cli(
        monkeypatch, capsys, *args
    )
    portland = docs / "store-portland.md"
    portland.write_text(portland.read_text().replace("for 10 days", "for 12 days"))
    out = run_cli(monkeypatch, capsys, *args)
    assert "articles  0 new, 1 changed, 0 removed, 2 unchanged" in out
    assert "changed   store-portland" in out and "chunks    2 embedded, 4 kept" in out


def test_cli_ranks_from_the_saved_vectors_with_no_model(monkeypatch, capsys):
    monkeypatch.setenv("EMBED_PROVIDER", "local")
    monkeypatch.setattr("deskmate.rag.index.get_embedder", lambda name: NoModel())
    monkeypatch.setattr("deskmate.rag.index.get_reranker", lambda name: NoModel())
    out = run_cli(monkeypatch, capsys, "stages")
    assert "hybrid+rerank-local        0.82      0.95   0.94" in out
    out = run_cli(
        monkeypatch, capsys, "search", "Which pedal has a reverse thread?", "--rerank", "local"
    )
    assert "  1     2.905  assembly#1" in out


# -- the saved runs and the recordings ----------------------------------------------


def saved(name: str, split: str = "dev", runs: int = 3) -> list[list[dict]]:
    return [stats.load_run(RUNS / f"{name}-{split}-{n}.jsonl") for n in range(1, runs + 1)]


@pytest.mark.parametrize(
    ("name", "faithful_", "correct_", "citations", "over_refusal"),
    [
        ("start", [(26, 30), (26, 31), (27, 31)], [33, 33, 33], [31, 33, 32], [1, 0, 0]),
        ("grounded", [(28, 31), (28, 31), (27, 31)], [33, 33, 33], [35, 35, 35], [0, 0, 0]),
        ("final", [(28, 30), (28, 30), (29, 31)], [33, 33, 33], [35, 35, 35], [1, 1, 0]),
        ("stuffed", [(26, 31), (29, 31), (28, 31)], [35, 35, 35], [35, 35, 34], [0, 0, 0]),
    ],
)
def test_the_saved_dev_runs(name, faithful_, correct_, citations, over_refusal):
    """Three real runs of each configuration, made on 2026-12-30. The lessons quote these."""
    runs = saved(name)
    assert [lab.tally(r, "faithful") for r in runs] == faithful_
    assert [lab.tally(r, "correct")[0] for r in runs] == correct_
    assert [lab.tally(r, "citations")[0] for r in runs] == citations
    assert [lab.tally(r, "declined-should-not")[0] for r in runs] == over_refusal
    assert all(lab.tally(r, "declined-should") == (4, 4) for r in runs)


def test_the_saved_runs_cost_and_the_heldout_check():
    final, stuffed_ = saved("final"), saved("stuffed")
    per_answer = [
        sum(r["cost_usd"] for rows in runs for r in rows) / 105 for runs in (final, stuffed_)
    ]
    assert [round(c, 6) for c in per_answer] == [0.000279, 0.0024]
    tokens = [
        sum(r["input_tokens"] for rows in runs for r in rows) / 105 for runs in (final, stuffed_)
    ]
    assert [round(t) for t in tokens] == [1641, 22577]

    start_held, final_held = saved("start", "heldout"), saved("final", "heldout", runs=2)
    assert [lab.tally(r, "correct") for r in start_held] == [(9, 13)] * 3
    assert [lab.tally(r, "correct") for r in final_held] == [(13, 13)] * 2
    assert [lab.tally(r, "faithful") for r in final_held] == [(11, 11)] * 2
    text = lab.compare(saved("start"), saved("grounded"), "faithful")
    assert "difference (B - A) +3.2 points" in text and "p = 0.219" in text


@pytest.mark.parametrize("name", ["start", "grounded", "final", "stuffed"])
def test_the_recorded_lab_runs_replay_without_a_key_or_a_model(monkeypatch, capsys, tmp_path, name):
    """recordings/ holds run 1 of each configuration: the answers and the judge's verdicts.
    The search half comes from the saved vectors, so the replay needs no model either.

    If this fails after you changed a prompt, an article, a chunker or the questions, the
    requests no longer match. Record again, with a key and the local models installed:
    EMBED_PROVIDER=local DESKMATE_REPLAY=record uv run python -m deskmate.rag lab --config NAME
    """
    replay(monkeypatch)
    monkeypatch.setattr("deskmate.rag.index.get_embedder", lambda provider: NoModel())
    monkeypatch.setattr("deskmate.rag.index.get_reranker", lambda provider: NoModel())
    path = tmp_path / "replayed.jsonl"
    out = run_cli(monkeypatch, capsys, "lab", "--config", name, "--save", str(path))

    def without_reasoning(rows):
        # Two configurations can send the judge the same request (same answer, same cited
        # passage). The recording keeps the later reply, so the verdict's wording may be
        # the other run's. Everything else must be the saved run exactly.
        for r in rows:
            for g in r["grades"]:
                if g["grader"] == "faithful":
                    g["reason"] = ""
        return rows

    replayed = without_reasoning(stats.load_run(path))
    assert replayed == without_reasoning(stats.load_run(RUNS / f"{name}-dev-1.jsonl"))
    assert "questions  35  (31 the help centre answers, 4 it does not)" in out


def test_the_recorded_calibration_replays_and_matches_the_saved_verdicts(monkeypatch, capsys):
    """Recorded with `--runs 3`, so the recording holds the third run."""
    replay(monkeypatch)
    out = run_cli(monkeypatch, capsys, "calibrate", "--judge", "judge/faithful-v1")
    assert "agreement            32/32 = 100%" in out
    rows = stats.load_run(RUNS.parent / "judge-runs-faithful-v1.jsonl")
    agree = [sum(r["verdicts"][i] == r["label"] for r in rows) for i in range(3)]
    assert agree == [31, 31, 32]
    (unstable,) = [r["id"] for r in rows if len(set(r["verdicts"])) > 1]
    assert unstable == "f15"


def test_the_recorded_token_count_of_the_corpus(monkeypatch, capsys):
    replay(monkeypatch)
    assert "tokens    21,714" in run_cli(monkeypatch, capsys, "corpus", "--tokens")


def test_blame_splits_wrong_answers_by_whether_the_text_was_retrieved():
    text = lab.blame(saved("start", "heldout"))
    assert "33 answers to questions the help centre answers, over 3 run(s)" in text
    lines = text.splitlines()
    assert lines[3].split()[4:6] == ["12", "3"]  # retrieved: 12 correct, 3 not
    assert lines[4].split()[4:6] == ["9", "9"]  # something missing: 9 right anyway, 9 not
    assert "no rows with a recall@5" in lab.blame(saved("stuffed"))
