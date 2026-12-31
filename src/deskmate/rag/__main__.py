"""Retrieval for DeskMate, from the command line.

    uv run python -m deskmate.rag corpus [--tokens]            # the articles, and their size
    uv run python -m deskmate.rag chunks --chunking titled-100 --doc store-portland
    uv run python -m deskmate.rag index --chunking titled-100  # build or update the index file
    uv run python -m deskmate.rag search "What does E42 mean?" --method hybrid --rerank local
    uv run python -m deskmate.rag grid                         # recall for each chunking
    uv run python -m deskmate.rag stages                       # recall after each search stage
    uv run python -m deskmate.rag retrieval --chunking fixed-50 --method vector --save a.jsonl
    uv run python -m deskmate.rag ask "How much is Kestrel Care?"          # DeskMate v2
    uv run python -m deskmate.rag lab --config start --runs 3 --save start   # start-1.jsonl ...
    uv run python -m deskmate.rag summary start-*.jsonl
    uv run python -m deskmate.rag compare --metric faithful --a start-*.jsonl --b grounded-*.jsonl
    uv run python -m deskmate.rag calibrate                    # measure the faithfulness judge

The embedder is the one named in EMBED_PROVIDER (local, fake or openai). With `local`, the
vectors saved in data/rag/cache-local.sqlite are used when the text is in that file, so the
experiments run without the model. `--no-saved` always runs the model.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

from ..evals import stats
from ..evals.calibrate import BASELINES, calibrate
from ..evals.calibrate import save as save_calibration
from ..llm import get_provider
from ..llm.replay import RecordingMissing
from ..meter import MeteredProvider
from ..search import SearchError, shorten
from . import lab
from .chunking import STRATEGIES, Chunking
from .corpus import as_one_prompt, count_corpus_tokens, load_corpus
from .grounding import (
    DEFAULT_JUDGE,
    calibration,
    faithfulness_judge,
    judge_system,
    load_labelled_answers,
)
from .index import build, cached_embedder, cached_reranker, open_store, sync
from .questions import evaluate, load_questions
from .retrieve import METHODS, LLMReranker, Retrieval, Retriever

GRID = [
    Chunking(strategy, size, overlap)
    for strategy in STRATEGIES
    for size in (50, 100, 200)
    for overlap in ((0, size // 5) if strategy == "fixed" else (0,))
]


def parse_chunking(label: str) -> Chunking:
    """ "titled-100" or "fixed-100-o20": strategy, size in words, overlap in words."""
    parts = label.split("-")
    try:
        overlap = int(parts[2][1:]) if len(parts) == 3 and parts[2].startswith("o") else 0
        if len(parts) not in (2, 3) or (len(parts) == 3 and not parts[2].startswith("o")):
            raise ValueError
        return Chunking(parts[0], int(parts[1]), overlap)
    except (ValueError, IndexError):
        raise argparse.ArgumentTypeError(
            f"{label!r} is not a chunking; write strategy-size or fixed-size-oOVERLAP, "
            f"for example titled-100 or fixed-100-o20 (strategies: {', '.join(STRATEGIES)})"
        ) from None


class Tools:
    """The embedder, the reranker and the chat model, each made the first time it is asked for."""

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.provider = os.environ.get("EMBED_PROVIDER", "openai")
        self._embedder = None
        self._rerankers: dict[str, object] = {}
        self._llm = None

    @property
    def embedder(self):
        if self._embedder is None:
            self._embedder = cached_embedder(
                self.provider, use_saved=not self.args.no_saved, fill=self.args.fill_cache
            )
        return self._embedder

    def reranker(self, name: str):
        if name == "none":
            return None
        if name == "local" and self.provider == "fake":
            name = "fake"  # an all-offline run: the fake embedder goes with the fake reranker
        if name not in self._rerankers:
            if name == "llm":
                self._rerankers[name] = LLMReranker(self.llm)
            else:
                self._rerankers[name] = cached_reranker(
                    name, use_saved=not self.args.no_saved, fill=self.args.fill_cache
                )
        return self._rerankers[name]

    @property
    def llm(self) -> MeteredProvider:
        if self._llm is None:
            ledger = getattr(self.args, "ledger", None)
            self._llm = MeteredProvider(get_provider(), ledger_path=ledger)
        return self._llm

    def retriever(self, chunking: Chunking, retrieval: Retrieval, articles=None) -> Retriever:
        embedder = None if retrieval.method == "keyword" else self.embedder
        if embedder is None:  # keyword search needs no vectors, so none are made
            from ..llm.embeddings import FakeEmbedder

            index = build(articles or load_corpus(), chunking, FakeEmbedder(8))
        else:
            index = build(articles or load_corpus(), chunking, embedder)
        return Retriever(index, embedder, retrieval, self.reranker(retrieval.rerank))

    def pipeline(self, config: lab.Config) -> lab.Pipeline:
        if config.stuffed:
            return lab.Pipeline.make(config)
        return lab.Pipeline.make(config, self.embedder, self.reranker(config.retrieval.rerank))

    def spend(self) -> str:
        if self._llm is None or not self._llm.ledger:
            return ""
        t = self._llm.totals()
        return (
            f"model calls  {t.calls}  ({t.input_tokens:,} tokens in, {t.output_tokens:,} out, "
            f"${t.cost_usd:.4f})"
        )


def add_retrieval_options(parser: argparse.ArgumentParser, chunking: str = "titled-100") -> None:
    parser.add_argument("--chunking", type=parse_chunking, default=chunking, metavar="LABEL")
    parser.add_argument("--method", choices=METHODS, default="hybrid")
    parser.add_argument("--rerank", choices=["none", "local", "fake", "llm"], default="none")
    parser.add_argument("--candidates", type=int, default=20, help="chunks the reranker reads")


def config_from(args: argparse.Namespace) -> lab.Config:
    """The named configuration, with any option given on the command line laid over it."""
    base = lab.CONFIGS[args.config]
    chunking = args.chunking or base.chunking
    retrieval = Retrieval(
        args.method or base.retrieval.method,
        args.rerank or base.retrieval.rerank,
        base.retrieval.candidates,
    )
    if os.environ.get("EMBED_PROVIDER") == "fake" and retrieval.rerank == "local":
        # An all-offline run: the fake embedder goes with the fake reranker.
        retrieval = Retrieval(retrieval.method, "fake", retrieval.candidates)
    changed = (chunking, retrieval, args.prompt or base.prompt, args.k or base.k) != (
        base.chunking,
        base.retrieval,
        base.prompt,
        base.k,
    )
    return lab.Config(
        base.name + ("*" if changed else ""),
        chunking,
        retrieval,
        args.prompt or base.prompt,
        args.k or base.k,
        base.stuffed,
    )


def add_config_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", choices=sorted(lab.CONFIGS), default="final")
    parser.add_argument("--chunking", type=parse_chunking, metavar="LABEL")
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--rerank", choices=["none", "local", "fake", "llm"])
    parser.add_argument("--prompt", metavar="NAME/VERSION", help="for example rag/mine")
    parser.add_argument("--k", type=int, help="passages given to the model")


def per_question_ms(retriever: Retriever, questions: int) -> str:
    return f"{sum(retriever.seconds.values()) * 1000 / max(questions, 1):.0f} ms"


# -- the commands -----------------------------------------------------------------


def cmd_corpus(args, tools: Tools) -> None:
    articles = load_corpus()
    if args.list:
        for a in articles:
            print(f"{a.doc:<28}{a.words:>5} words  {a.updated or '-':<11} {a.title}")
        print()
    words = sum(a.words for a in articles)
    longest = max(articles, key=lambda a: a.words)
    print(f"articles  {len(articles)}")
    print(f"words     {words:,}  (longest: {longest.doc}, {longest.words} words)")
    print(f"characters {len(as_one_prompt(articles)):,}, as one prompt with an <article> tag each")
    if args.tokens:
        count = count_corpus_tokens(tools.llm, articles)
        if count is None:
            print(f"tokens    the {tools.llm.name} provider cannot count tokens")
        else:
            note = " (an estimate: four characters per token)" if tools.llm.name == "fake" else ""
            print(f"tokens    {count:,}{note}")


def cmd_chunks(args, tools: Tools) -> None:
    articles = [a for a in load_corpus() if args.doc in (None, a.doc)]
    if not articles:
        sys.exit(f"no article named {args.doc!r}")
    chunks = args.chunking.split_all(articles)
    if args.doc:
        for chunk in chunks:
            print(f"--- {chunk.id}  ({chunk.words} words)")
            print(chunk.indexed)
            print()
    sizes = [c.words for c in chunks]
    print(
        f"{args.chunking.label}: {len(chunks)} chunks from {len(articles)} article(s), "
        f"{sum(sizes) / len(sizes):.0f} words each on average (shortest {min(sizes)}, "
        f"longest {max(sizes)})"
    )


def cmd_index(args, tools: Tools) -> None:
    path = args.db or Path(f"rag-{tools.provider}.sqlite")
    directory = args.docs or None
    articles = load_corpus(directory) if directory else load_corpus()
    report = sync(path, articles, args.chunking, tools.embedder)
    index = open_store(path)
    print(f"index     {path}  ({index.provider}: {index.model}, chunks {index.chunking})")
    print(report.text())
    print(f"total     {len(index.chunks)} chunks, {path.stat().st_size:,} bytes")


def cmd_search(args, tools: Tools) -> None:
    retrieval = Retrieval(args.method, args.rerank, args.candidates)
    retriever = tools.retriever(args.chunking, retrieval)
    hits = retriever.search(args.question, args.k)
    print(f"question  {args.question}")
    print(f"search    chunks {args.chunking.label}, {retrieval.label}")
    print()
    for position, hit in enumerate(hits, start=1):
        text = " ".join(hit.chunk.indexed.split())
        print(f"  {position}  {hit.score:8.3f}  {hit.chunk.id:<30}{shorten(text, 80)}")
    if not hits:
        print("  nothing found")


def cmd_retrieval(args, tools: Tools) -> None:
    retrieval = Retrieval(args.method, args.rerank, args.candidates)
    questions = load_questions(split=args.split)
    retriever = tools.retriever(args.chunking, retrieval)
    report = evaluate(lambda q: retriever.search(q, k=20), questions, retrieval.label)
    print(f"search     chunks {args.chunking.label}, {retrieval.label}")
    print(f"questions  {len(report.results)} with an answer in the help centre ({args.split})")
    print()
    kinds = sorted({r.question.kind for r in report.results})
    print(f"{'kind':<12}{'questions':>9}{'recall@1':>10}{'recall@5':>10}")
    for kind in kinds:
        n = sum(r.question.kind == kind for r in report.results)
        print(f"{kind:<12}{n:>9}{report.recall(1, kind):>10.2f}{report.recall(5, kind):>10.2f}")
    print(f"{'all':<12}{len(report.results):>9}{report.recall(1):>10.2f}{report.recall(5):>10.2f}")
    print(f"MRR        {report.mrr:.2f}")
    if args.save:
        lab.save(report.rows(), args.save)
    if args.misses:
        print()
        print("not everything needed is in the top 5:")
        print(report.misses() or "  nothing missed")


def cmd_grid(args, tools: Tools) -> None:
    questions = load_questions(split=args.split)
    retrieval = Retrieval(args.method, args.rerank)
    articles = load_corpus()
    embedder = "no embedder" if args.method == "keyword" else f"embedder {tools.provider}"
    print(f"search     {retrieval.label}, {embedder}")
    print(f"questions  {sum(q.answerable for q in questions)} ({args.split})")
    print()
    print(
        f"{'chunking':<16}{'chunks':>7}{'words':>7}{'recall@1':>10}{'recall@5':>10}{'MRR':>7}"
        f"{'top-5 words':>13}"
    )
    for chunking in GRID:
        retriever = tools.retriever(chunking, retrieval, articles)
        sent: list[int] = []

        def search(q: str, retriever=retriever, sent=sent):
            hits = retriever.search(q, k=20)
            sent.append(sum(len(h.chunk.indexed.split()) for h in hits[:5]))
            return hits

        report = evaluate(search, questions)
        chunks = retriever.index.chunks
        print(
            f"{chunking.label:<16}{len(chunks):>7}"
            f"{sum(c.words for c in chunks) / len(chunks):>7.0f}"
            f"{report.recall(1):>10.2f}{report.recall(5):>10.2f}{report.mrr:>7.2f}"
            f"{sum(sent) / len(sent):>13.0f}"
        )
    print()
    print(
        "words: mean words per chunk. top-5 words: mean words in the five chunks a question gets."
    )


STAGES = [
    Retrieval("keyword"),
    Retrieval("vector"),
    Retrieval("hybrid"),
    Retrieval("hybrid", rerank="local"),
]


def cmd_stages(args, tools: Tools) -> None:
    questions = load_questions(split=args.split)
    answerable = sum(q.answerable for q in questions)
    articles = load_corpus()
    stages = list(STAGES)
    if tools.provider == "fake":
        stages[-1] = Retrieval("hybrid", rerank="fake")
    if args.llm_rerank:
        stages.append(Retrieval("hybrid", rerank="llm"))
    print(f"chunks     {args.chunking.label}, embedder {tools.provider}")
    print(f"questions  {answerable} ({args.split})")
    print()
    print(f"{'search':<22}{'recall@1':>9}{'recall@5':>10}{'MRR':>7}{'per question':>14}")
    reports = {}
    for retrieval in stages:
        retriever = tools.retriever(args.chunking, retrieval, articles)
        started = time.perf_counter()
        report = evaluate(lambda q, r=retriever: r.search(q, k=20), questions, retrieval.label)
        elapsed = (time.perf_counter() - started) * 1000 / answerable
        reports[retrieval.label] = report
        print(
            f"{retrieval.label:<22}{report.recall(1):>9.2f}{report.recall(5):>10.2f}"
            f"{report.mrr:>7.2f}{elapsed:>11.0f} ms"
        )
        if args.save:
            lab.save(report.rows(), f"{args.save}-{retrieval.label}.jsonl")
    print()
    if not args.no_saved and tools.provider == "local":
        print("times are with saved vectors and scores; run with --no-saved to time the models")
    if tools.spend():
        print(tools.spend() + "  for the chat model as reranker")
    if args.kinds:
        print()
        kinds = sorted({r.question.kind for r in next(iter(reports.values())).results})
        for k_top in (1, 5):
            print(f"recall@{k_top} by kind of question")
            print(f"{'search':<22}" + "".join(f"{k:>11}" for k in kinds))
            for label, report in reports.items():
                cells = "".join(f"{report.recall(k_top, k):>11.2f}" for k in kinds)
                print(f"{label:<22}{cells}")
            print()


def cmd_ask(args, tools: Tools) -> None:
    config = config_from(args)
    pipeline = tools.pipeline(config)
    reply = pipeline.reply(tools.llm, args.question)
    print(f"config    {config.describe()}")
    print(f"question  {args.question}")
    print()
    if not config.stuffed:
        print("retrieved")
        for chunk in reply.retrieved:
            mark = "*" if chunk.id in reply.citations else " "
            print(f" {mark} {chunk.id:<30}{shorten(' '.join(chunk.text.split()), 70)}")
        print()
    print(f"answer    {reply.answer}")
    print(f"cites     {', '.join(reply.citations) or '-'}")
    print(f"declined  {'yes' if reply.abstain else 'no'}")
    if tools.llm.name == "fake":
        print("\n(the fake provider wrote no answer: it quoted the first passage back)")
    print()
    print(tools.spend())


def cmd_lab(args, tools: Tools) -> None:
    config = config_from(args)
    questions = load_questions(split=args.split)
    pipeline = tools.pipeline(config)
    judge = None
    if tools.llm.name == "fake":
        print("fake provider: each answer is the first passage quoted back; nothing is judged\n")
    elif not args.no_judge:
        judge = faithfulness_judge(tools.llm, system=judge_system(args.judge))
    print(f"config  {config.describe()}")
    print(f"split   {args.split}")
    runs = []
    for number in range(1, args.runs + 1):
        rows = lab.run(pipeline, tools.llm, questions, judge)
        runs.append(rows)
        if args.save and args.save.endswith(".jsonl") and args.runs == 1:
            lab.save(rows, args.save)
        elif args.save:
            lab.save(rows, f"{args.save}-{number}.jsonl")
    print()
    if args.runs == 1:
        print(lab.summary(runs[0]))
    else:
        print(lab.runs_summary(runs))
    if args.failures:
        print()
        print(lab.failures(runs[0]) or "no failures")
    print()
    print(tools.spend() + "  answers and judge together")


def cmd_summary(args, tools: Tools) -> None:
    runs = [stats.load_run(f) for f in args.files]
    print(lab.summary(runs[0]) if len(runs) == 1 else lab.runs_summary(runs))
    if args.blame:
        print()
        print(lab.blame(runs))
    if args.failures:
        print()
        print(lab.failures(runs[0]) or "no failures")


def cmd_compare(args, tools: Tools) -> None:
    a = [stats.load_run(f) for f in args.a]
    b = [stats.load_run(f) for f in args.b]
    print(lab.compare(a, b, args.metric))


def cmd_calibrate(args, tools: Tools) -> None:
    rows = load_labelled_answers(args.data) if args.data else load_labelled_answers()
    if args.baseline:
        result = calibrate(
            [r.as_labelled() for r in rows],
            BASELINES[args.baseline],
            name=f"baseline: {args.baseline} all",
        )
    else:
        if tools.llm.name == "fake":
            sys.exit(
                "a judge needs a real provider: the fake provider cannot grade an answer.\n"
                "With no key, try `--baseline pass`, or replay the recorded run with "
                "DESKMATE_REPLAY=replay."
            )
        judge = faithfulness_judge(tools.llm, system=judge_system(args.judge))
        result = calibration(judge, rows, name=args.judge, runs=args.runs)
    if args.save:
        save_calibration(result, args.save)
    if args.show:
        index = next((i for i, row in enumerate(rows) if row.id == args.show), None)
        if index is None:
            sys.exit(f"no labelled answer with id {args.show!r}")
        row = rows[index]
        print(f"Q: {row.question}\n")
        for passage in row.passages:
            print(f"[{passage['id']}] {passage['text']}\n")
        print(f"A: {row.answer}\n")
        print(f"reference  {row.label}  {row.reason}  [{row.source}]")
        for run in result.runs:
            print(f"judge      {'pass' if run[index].passed else 'fail'}  {run[index].reason}")
    else:
        print(result.report())
    if tools.spend():
        print()
        print(tools.spend())


def main() -> None:
    parser = argparse.ArgumentParser(prog="deskmate.rag", description="Retrieval for DeskMate.")
    parser.add_argument("--no-saved", action="store_true", help="always run the embedding model")
    parser.add_argument("--fill-cache", action="store_true", help=argparse.SUPPRESS)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("corpus", help="the articles and their size")
    p.add_argument("--list", action="store_true", help="one line per article")
    p.add_argument("--tokens", action="store_true", help="count the tokens with the provider")
    p.set_defaults(run=cmd_corpus)

    p = sub.add_parser("chunks", help="split the articles and show the chunks")
    p.add_argument("--chunking", type=parse_chunking, default="titled-100", metavar="LABEL")
    p.add_argument("--doc", help="print the chunks of one article")
    p.set_defaults(run=cmd_chunks)

    p = sub.add_parser("index", help="build the index file, or update it after a change")
    p.add_argument("--chunking", type=parse_chunking, default="titled-100", metavar="LABEL")
    p.add_argument("--db", type=Path, help="the file (default: rag-<provider>.sqlite)")
    p.add_argument("--docs", type=Path, help="a folder of articles (default: data/helpdocs-v2)")
    p.set_defaults(run=cmd_index)

    p = sub.add_parser("search", help="the chunks found for one question")
    p.add_argument("question")
    add_retrieval_options(p)
    p.add_argument("--k", type=int, default=5)
    p.set_defaults(run=cmd_search)

    p = sub.add_parser("retrieval", help="recall@k and MRR of one search configuration")
    add_retrieval_options(p)
    p.add_argument("--split", choices=["dev", "heldout"], default="dev")
    p.add_argument("--save", metavar="PATH", help="one row per question, for `compare`")
    p.add_argument("--misses", action="store_true", help="list the questions it missed")
    p.set_defaults(run=cmd_retrieval)

    p = sub.add_parser("grid", help="the chunking experiment: recall for each strategy and size")
    p.add_argument("--method", choices=METHODS, default="vector")
    p.add_argument("--rerank", choices=["none", "local", "fake"], default="none")
    p.add_argument("--split", choices=["dev", "heldout"], default="dev")
    p.set_defaults(run=cmd_grid)

    p = sub.add_parser("stages", help="recall after each stage: keyword, vector, hybrid, rerank")
    p.add_argument("--chunking", type=parse_chunking, default="titled-100", metavar="LABEL")
    p.add_argument("--split", choices=["dev", "heldout"], default="dev")
    p.add_argument("--kinds", action="store_true", help="also recall@5 by kind of question")
    p.add_argument("--llm-rerank", action="store_true", help="add the chat model as a reranker")
    p.add_argument("--save", metavar="PREFIX", help="one file of rows per stage")
    p.add_argument("--ledger", metavar="PATH", help="append every model call as a JSON line")
    p.set_defaults(run=cmd_stages)

    p = sub.add_parser("ask", help="DeskMate v2: one question, answered from what was retrieved")
    p.add_argument("question")
    add_config_options(p)
    p.add_argument("--ledger", metavar="PATH")
    p.set_defaults(run=cmd_ask)

    p = sub.add_parser("lab", help="run the questions through one configuration and grade")
    add_config_options(p)
    p.add_argument("--split", choices=["dev", "heldout"], default="dev")
    p.add_argument("--runs", type=int, default=1)
    p.add_argument(
        "--save",
        metavar="PREFIX",
        help="writes PREFIX-1.jsonl, PREFIX-2.jsonl, ... (one run: a .jsonl name is used as is)",
    )
    p.add_argument("--judge", default=DEFAULT_JUDGE, metavar="NAME/VERSION")
    p.add_argument("--no-judge", action="store_true", help="skip the faithfulness judge")
    p.add_argument("--failures", action="store_true", help="list each failed row of run 1")
    p.add_argument("--ledger", metavar="PATH")
    p.set_defaults(run=cmd_lab)

    p = sub.add_parser("summary", help="the numbers of saved runs of one configuration")
    p.add_argument("files", nargs="+")
    p.add_argument("--failures", action="store_true")
    p.add_argument("--blame", action="store_true", help="wrong answers: search or model?")
    p.set_defaults(run=cmd_summary)

    p = sub.add_parser("compare", help="two configurations on the same questions, one measure")
    p.add_argument("--metric", choices=lab.METRICS, required=True)
    p.add_argument("--a", nargs="+", required=True, metavar="FILE")
    p.add_argument("--b", nargs="+", required=True, metavar="FILE")
    p.set_defaults(run=cmd_compare)

    p = sub.add_parser("calibrate", help="measure the faithfulness judge on labelled answers")
    p.add_argument("--judge", default=DEFAULT_JUDGE, metavar="NAME/VERSION")
    p.add_argument("--baseline", choices=sorted(BASELINES), help="no model: pass (or fail) all")
    p.add_argument("--data", type=Path)
    p.add_argument("--runs", type=int, default=1)
    p.add_argument("--save", metavar="PATH")
    p.add_argument("--show", metavar="ID")
    p.add_argument("--ledger", metavar="PATH")
    p.set_defaults(run=cmd_calibrate)

    args = parser.parse_args()
    try:
        args.run(args, Tools(args))
    except (SearchError, RecordingMissing, RuntimeError) as error:
        sys.exit(f"error: {error}")


if __name__ == "__main__":
    main()
