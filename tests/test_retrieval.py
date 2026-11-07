"""Tests for reference parsing, aliases, metrics, and retrieval on the built corpus."""

import math
from pathlib import Path

import pytest

from constitution_rag import store
from constitution_rag.cli import DEFAULT_DB
from constitution_rag.evaluation import dataset
from constitution_rag.evaluation.metrics import matches, ndcg_at_k, recall_at_k, reciprocal_rank
from constitution_rag.retrieval import aliases, lexical
from constitution_rag.retrieval.refparser import parse

needs_corpus = pytest.mark.skipif(not DEFAULT_DB.exists(), reason="corpus not built")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("What does Article 370 say?", [("article", "370", [])]),
        ("Explain Art. 19(1)(a)", [("article", "19", ["1", "a"])]),
        ("article 21-a", [("article", "21A", [])]),
        ("Articles 32 and 226", [("article", "32", []), ("article", "226", [])]),
        ("sub-clause (a) of clause (1) of article 19", [("article", "19", ["1", "a"])]),
        ("अनुच्छेद 21", [("article", "21", [])]),
        ("What did the 42nd amendment change?", [("amendment", "42", [])]),
        ("the Forty-fourth Amendment", [("amendment", "44", [])]),
        ("Part 3", [("part", "III", [])]),
    ],
)
def test_parse_references(text, expected):
    """Reference mentions are found with normalised numbers and clause paths."""
    got = [(m.kind, m.number, m.path) for m in parse(text)]
    assert got == expected


def test_parse_article_range():
    """'Articles 14 to 18' expands to each Article in the range."""
    assert [m.number for m in parse("Articles 14 to 18")] == ["14", "15", "16", "17", "18"]


def test_parse_schedule_list_entry():
    """A State List entry is read as Seventh Schedule, List II, entry n."""
    (m,) = parse("Is police entry 2 of the State List?")
    assert (m.kind, m.number, m.list_, m.entry) == ("schedule", "7", "II", "2")


def test_aliases_replace_everyday_terms():
    """'Lok Sabha' becomes the Constitution's 'House of the People'."""
    assert aliases.expand("term of the Lok Sabha") == "term of office continue for of the House of the People"


def test_query_terms_drop_stopwords():
    """Question words and generic words are not searched for."""
    assert lexical.query_terms("What does the Constitution say about money bills?") == ["money", "bills"]


def test_metrics_credit_ancestors_and_descendants_but_not_containers():
    """An Article is credited for its clause and vice versa; a Part is not."""
    kinds = {"art:21": "article", "part:III": "part", "art:19": "article", "art:19:cl:1": "clause"}
    assert matches("art:19", "art:19:cl:1", kinds)
    assert matches("art:19:cl:1", "art:19", kinds)
    assert not matches("part:III", "art:21", kinds)
    assert not matches("art:2", "art:21", kinds)


def test_metric_values():
    """Recall, MRR and nDCG on a small hand-checked example."""
    kinds = {}
    retrieved = ["art:1", "art:21", "art:14"]
    assert recall_at_k(retrieved, ["art:21", "art:32"], 3, kinds) == 0.5
    assert reciprocal_rank(retrieved, ["art:21"], kinds) == 0.5
    assert math.isclose(ndcg_at_k(retrieved, ["art:21"], 10, kinds), 1 / math.log2(3))
    assert math.isnan(recall_at_k(retrieved, [], 5, kinds))


@needs_corpus
def test_dev_set_is_valid_against_corpus():
    """Every gold id exists and every key fact is supported by the gold provisions."""
    con = store.connect(Path(DEFAULT_DB))
    assert dataset.validate(dataset.load(Path("eval/gold/dev.jsonl")), con) == []


@needs_corpus
def test_lookup_retrieval_pins_exact_reference():
    """An explicit reference is returned first, ahead of keyword results."""
    from constitution_rag.retrieval.retriever import Retriever

    res = Retriever(store.connect(Path(DEFAULT_DB)), "lookup+bm25+aliases").retrieve("What does Article 19(1)(a) say?")
    assert res.provisions[0] == "art:19:cl:1:sub:a"


@needs_corpus
def test_nonexistent_article_is_reported():
    """'Article 400' is flagged as non-existent rather than retrieved."""
    from constitution_rag.retrieval.retriever import Retriever

    res = Retriever(store.connect(Path(DEFAULT_DB))).retrieve("Quote Article 400")
    assert res.references and not res.references[0].exists


@needs_corpus
def test_chunks_fit_embedding_limit():
    """No chunk exceeds the embedding model's 2,048-token input limit (estimated)."""
    con = store.connect(Path(DEFAULT_DB))
    assert con.execute("SELECT max(token_est) FROM chunks").fetchone()[0] < 2048


def test_rrf_rewards_agreement():
    """An item ranked well by both lists beats one ranked first by a single list."""
    from constitution_rag.retrieval.retriever import rrf

    fused = dict(rrf([["a", "b", "c"], ["b", "d", "a"]], k=60))
    assert fused["b"] > fused["a"] > fused["d"]


class FakeDense:
    """Dense searcher stand-in returning a fixed ranking."""

    def __init__(self, chunks):
        """Remember the chunk ids to return."""
        self.chunks = chunks

    def search(self, query, k):
        """Return the fixed chunks with decreasing scores."""
        return [(c, 1.0 - i / 100) for i, c in enumerate(self.chunks[:k])]


class FakeReranker:
    """Reranker stand-in that prefers passages mentioning a keyword."""

    def __init__(self, keyword):
        """Set the preferred keyword."""
        self.keyword = keyword
        from constitution_rag.retrieval.rerank import RerankStats

        self.last = RerankStats()

    def score(self, query, passages):
        """Score 1.0 for passages containing the keyword, else 0.1."""
        return [1.0 if self.keyword in p else 0.1 for p in passages]


@needs_corpus
def test_rerank_reorders_candidates_but_keeps_pinned_references():
    """Reranking reorders first-stage candidates; exact references stay first."""
    from constitution_rag.retrieval.retriever import Retriever

    con = store.connect(Path(DEFAULT_DB))
    dense = FakeDense(["art:14", "art:21A", "art:21"])
    r = Retriever(con, "hybrid+rerank", dense=dense, reranker=FakeReranker("education"))
    res = r.retrieve("Compare Article 19 with the right to education")
    assert res.provisions[0] == "art:19"  # pinned by reference lookup
    assert res.provisions[1] == "art:21A"  # promoted by the reranker
    assert res.top_rerank_score == 1.0


@needs_corpus
def test_every_hybrid_config_uses_lookup():
    """Regression: hybrid variants must all pin explicit references (hybrid+rerank once skipped it)."""
    from constitution_rag.retrieval.retriever import CONFIGS, Retriever

    con = store.connect(Path(DEFAULT_DB))
    for config in (c for c in CONFIGS if c.startswith("hybrid")):
        r = Retriever(con, config, dense=FakeDense(["art:14"]), reranker=FakeReranker("x"))
        assert r.retrieve("What does Article 21 say?").provisions[0] == "art:21", config


def test_vector_cache_works_across_threads(tmp_path):
    """Regression: the server opens the cache on one thread and queries it from request threads."""
    import threading

    import numpy as np

    from constitution_rag.retrieval.dense import VectorCache

    cache = VectorCache(tmp_path / "v.sqlite", 4)
    cache.put_many({"k": np.ones(4, dtype=np.float32)})
    errors, results = [], []

    def worker():
        """Read and write the cache from another thread."""
        try:
            results.append(cache.get_many(["k"]))
            cache.put_many({"j": np.zeros(4, dtype=np.float32)})
        except Exception as exc:  # noqa: BLE001 - the test records any failure
            errors.append(exc)

    t = threading.Thread(target=worker)
    t.start()
    t.join()
    assert not errors
    assert "k" in results[0] and "j" in cache.get_many(["j"])
