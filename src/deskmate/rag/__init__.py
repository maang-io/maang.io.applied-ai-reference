"""Retrieval for DeskMate: split the help centre into chunks, find the right ones, answer from them.

    corpus.py     the larger help centre (data/helpdocs-v2) and its size in tokens
    chunking.py   three ways to split an article into chunks
    index.py      embed the chunks, store them in SQLite, re-embed only what changed
    retrieve.py   keyword search, vector search, a hybrid of the two, and a reranker
    questions.py  the retrieval questions, and recall@k and MRR
    answer.py     DeskMate v2: answer from the retrieved passages, cite them, or decline
    grounding.py  the citation check and the faithfulness judge
    lab.py        the eval of the whole pipeline

Run it: `uv run python -m deskmate.rag --help`
"""
