"""Tests for answer-level scoring (no model calls)."""

import math
from pathlib import Path

import pytest

from constitution_rag import store
from constitution_rag.cli import DEFAULT_DB
from constitution_rag.evaluation.answer_eval import fact_variants, score_item
from constitution_rag.evaluation.dataset import Item

pytestmark = pytest.mark.skipif(not DEFAULT_DB.exists(), reason="corpus not built")


@pytest.fixture(scope="module")
def ctx():
    """Return the corpus and provision kinds."""
    from constitution_rag.corpus import Corpus

    con = store.connect(Path(DEFAULT_DB))
    return Corpus(con), dict(con.execute("SELECT id, kind FROM provisions").fetchall())


def test_fact_variants_accept_other_spellings():
    """Dates and amendment ordinals match the way answers usually write them."""
    assert "1 april 2010" in fact_variants("2010-04-01")
    assert "86th" in fact_variants("Eighty-sixth")
    assert "35 years" in fact_variants("thirty-five years")


def item(**kw):
    """Build a gold item with defaults."""
    base = {
        "id": "t",
        "question": "q",
        "type": "conceptual",
        "difficulty": "easy",
        "expected_behaviour": "answer",
        "gold_required": ["art:21A"],
        "gold_acceptable": [],
        "key_facts": ["Eighty-sixth", "2010-04-01"],
    }
    return Item(**{**base, **kw})


def test_score_rewards_correct_cited_answer(ctx):
    """A correct answer citing the gold provision with an exact short quote scores fully."""
    corpus, kinds = ctx
    resp = {
        "answer_type": "answer",
        "summary": "Inserted by the 86th Amendment, in force from 1 April 2010.",
        "claims": [{"text": "x", "citations": [{"provision_id": "art:21A", "quote": "free and compulsory education"}]}],
        "sources": [],
        "verification": {"total": 1, "verified": 1, "dropped": 0},
    }
    s = score_item(item(), resp, corpus, kinds)
    assert s["behaviour_ok"] == 1 and s["key_fact_recall"] == 1
    assert s["citation_precision"] == 1 and s["citation_recall"] == 1
    assert s["quote_exact_rate"] == 1 and s["quote_words"] == 4 and s["quote_coverage"] < 0.5


def test_score_penalises_wrong_citation_and_invented_quote(ctx):
    """Citing the wrong provision and a quote not in the text both show up."""
    corpus, kinds = ctx
    resp = {
        "answer_type": "answer",
        "summary": "Education is a right.",
        "claims": [
            {
                "text": "x",
                "citations": [
                    {"provision_id": "art:45", "quote": "education is free for all"},
                    {"provision_id": "art:999", "quote": ""},
                ],
            }
        ],
        "sources": [],
    }
    s = score_item(item(), resp, corpus, kinds)
    assert s["citation_precision"] == 0 and s["citation_recall"] == 0
    assert s["invalid_citations"] == 1 and s["quote_exact_rate"] == 0 and s["key_fact_recall"] == 0


def test_score_behaviour_mapping(ctx):
    """An out-of-scope reply satisfies a decline_scope item; retrieval metrics are not applicable."""
    corpus, kinds = ctx
    s = score_item(
        item(expected_behaviour="decline_scope", gold_required=[], key_facts=[]),
        {"answer_type": "out_of_scope", "summary": "Not about the Constitution.", "claims": [], "sources": []},
        corpus,
        kinds,
    )
    assert s["behaviour_ok"] == 1 and math.isnan(s["citation_recall"]) and math.isnan(s["key_fact_recall"])
