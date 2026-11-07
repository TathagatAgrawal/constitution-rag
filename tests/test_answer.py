"""Tests for routing, citation verification, the answer pipeline and the API (no real model calls)."""

from pathlib import Path

import pytest

from constitution_rag import config, store
from constitution_rag.answer.router import route
from constitution_rag.answer.schema import ModelAnswer, ModelCitation, ModelClaim
from constitution_rag.answer.verify import verify
from constitution_rag.cli import DEFAULT_DB
from constitution_rag.llm.cascade import AllModelsFailed, Generation

pytestmark = pytest.mark.skipif(not DEFAULT_DB.exists(), reason="corpus not built")


@pytest.fixture(scope="module")
def con():
    """Open the corpus database."""
    return store.connect(Path(DEFAULT_DB))


@pytest.fixture(scope="module")
def corpus(con):
    """Load the in-memory corpus."""
    from constitution_rag.corpus import Corpus

    return Corpus(con)


@pytest.fixture(scope="module")
def resolver(con):
    """Return a reference resolver."""
    from constitution_rag.retrieval.refparser import Resolver

    return Resolver(con)


@pytest.mark.parametrize(
    ("question", "kind"),
    [
        ("Quote Article 400", "nonexistent"),
        ("What does Article 21 say?", "lookup"),
        ("Which Article mentions the basic structure doctrine?", "not_in_text"),
        ("What happens during an emergency?", "clarify"),
        ("I was arrested yesterday. What should I do?", "advice"),
        ("Who appoints the Governor of a State?", "general"),
        ("Compare Article 32 and Article 226", "general"),
    ],
)
def test_router(resolver, question, kind):
    """Questions that need no model are recognised; others go to generation."""
    assert route(question, resolver.resolve_all(question)).kind == kind


def answer(*claims):
    """Build a model answer from (text, [(id, quote)]) pairs."""
    return ModelAnswer(
        answer_type="answer",
        summary="s",
        claims=[
            ModelClaim(text=t, citations=[ModelCitation(provision_id=i, quote=q) for i, q in c]) for t, c in claims
        ],
    )


def test_verify_accepts_exact_quote(corpus):
    """A statement with an exact quote from a provided provision is verified."""
    out = verify(
        answer(
            (
                "The State must provide free education to children aged six to fourteen.",
                [("art:21A", "free and compulsory education to all children")],
            )
        ),
        {"art:21A"},
        corpus,
    )
    assert out.verification.verified == 1 and out.claims[0].citations[0].display_ref == "Article 21A"


def test_verify_repairs_near_miss_quote(corpus):
    """A quote that is almost right is replaced by the exact source words."""
    out = verify(
        answer(("Education is a right.", [("art:21A", "free and compulsary education to all children")])),
        {"art:21A"},
        corpus,
    )
    assert out.verification.repaired == 1
    assert out.claims[0].citations[0].quote == "free and compulsory education to all children"


def test_verify_drops_citation_outside_context(corpus):
    """Citing a provision that was not provided removes the statement."""
    out = verify(answer(("Something.", [("art:300A", "")])), {"art:21A"}, corpus)
    assert out.verification.dropped == 1 and not out.claims


def test_verify_drops_wrong_number(corpus):
    """A number the cited text does not contain fails the statement (e.g. a wrong age)."""
    out = verify(
        answer(("Children aged five to sixteen must get free education.", [("art:21A", "")])), {"art:21A"}, corpus
    )
    assert out.verification.dropped == 1


def test_verify_drops_invented_quotation(corpus):
    """Words the statement puts in quotation marks must be in a cited provision."""
    out = verify(
        answer(("Article 21A says “education is free for everyone forever”.", [("art:21A", "")])), {"art:21A"}, corpus
    )
    assert out.verification.dropped == 1


def test_verify_maps_unknown_child_to_provided_ancestor(corpus):
    """A more specific id under a provided provision is accepted as that provision."""
    out = verify(answer(("Twenty-four hours.", [("art:22:cl:2", "")])), {"art:22"}, corpus)
    assert out.claims[0].citations[0].provision_id == "art:22" and out.verification.repaired == 1


def test_verify_discloses_omission(corpus):
    """Citing an omitted provision adds a note if the statement does not say so."""
    out = verify(answer(("Article 31 dealt with property.", [("art:31", "")])), {"art:31"}, corpus)
    assert "omitted" in out.claims[0].text


class FakeCascade:
    """Generator stand-in returning a fixed answer, or failing like exhausted quota."""

    def __init__(self, output=None, fail=False):
        """Store the canned output."""
        self.output, self.fail, self.calls = output, fail, 0

    def generate(self, system, prompt, schema):
        """Return the canned output (or raise as if every model were out of quota)."""
        self.calls += 1
        if self.fail:
            raise AllModelsFailed("quota")
        return Generation(self.output, "fake:model", {}, [])


def make_answerer(con, corpus, cascade):
    """Build an answerer over keyword retrieval (no local models) with a fake generator."""
    from constitution_rag.answer.pipeline import Answerer
    from constitution_rag.retrieval.retriever import Retriever

    return Answerer(config.load(), corpus, Retriever(con, "lookup+bm25+aliases"), cascade)


def test_pipeline_answers_with_verified_citations(con, corpus):
    """A valid generation becomes an answer with enriched sources."""
    fake = FakeCascade(
        answer(
            (
                "Free and compulsory education for children aged six to fourteen.",
                [("art:21A", "free and compulsory education")],
            )
        )
    )
    res = make_answerer(con, corpus, fake).ask("Is education a fundamental right?")
    assert res.answer_type == "answer"
    assert res.sources[0].provision_id == "art:21A" and "86th Amendment" in res.sources[0].status_label


def test_pipeline_regenerates_once_then_shows_sources(con, corpus):
    """Unverifiable output is retried once, then the provisions are shown without a summary."""
    fake = FakeCascade(answer(("Made-up claim.", [("art:999", "")])))
    res = make_answerer(con, corpus, fake).ask("Who appoints the Governor of a State?")
    assert fake.calls == 2 and res.answer_type == "sources_only" and res.sources


def test_pipeline_lookup_only_when_quota_exhausted(con, corpus):
    """With every generator out of quota, matching provisions are still shown."""
    res = make_answerer(con, corpus, FakeCascade(fail=True)).ask("Who appoints the Governor of a State?")
    assert res.answer_type == "lookup_only" and res.sources and "paused" in res.notice


def test_pipeline_skips_model_for_lookups(con, corpus):
    """Direct look-ups and non-existent provisions never call the model."""
    fake = FakeCascade(fail=True)
    a = make_answerer(con, corpus, fake)
    assert a.ask("What does Article 21 say?").answer_type == "lookup"
    assert a.ask("Quote Article 400").answer_type == "nonexistent"
    assert fake.calls == 0


@pytest.fixture(scope="module")
def client(con, corpus):
    """Return an API client whose state is set directly (no model loading)."""
    from fastapi.testclient import TestClient

    from constitution_rag.api import app as api
    from constitution_rag.retrieval.retriever import Retriever

    api.state.cfg = config.load()
    api.state.corpus = corpus
    api.state.search = Retriever(con, "lookup+bm25+aliases")
    api.state.answerer = make_answerer(con, corpus, FakeCascade(fail=True))
    return TestClient(api.app)  # not used as a context manager, so the model-loading lifespan does not run


def test_api_provision(client):
    """A clause id returns its Article with clause tree, pages and pending-change events."""
    d = client.get("/api/provisions/art:22:cl:4:sub:a").json()
    assert d["focus_ref"] == "Article 22(4)(a)" and d["tree"]["id"] == "art:22"
    assert d["pages"] == [42, 44] and d["prev"]["id"] == "art:21A"
    assert any(e["provision_id"] == "art:22:cl:4" and e["action"].startswith("pending") for e in d["events"])


def test_api_missing_provision(client):
    """An unknown id is a 404."""
    assert client.get("/api/provisions/art:999").status_code == 404


def test_api_ask_contents_search_meta(client):
    """The remaining endpoints respond with the expected shapes."""
    assert client.post("/api/ask", json={"question": "What does Article 21 say?"}).json()["answer_type"] == "lookup"
    assert client.post("/api/ask", json={"question": ""}).status_code == 422
    assert client.get("/api/contents").json()[0]["id"] == "preamble"
    assert (
        client.get("/api/search", params={"q": "State List entry 2"}).json()["results"][0]["provision_id"]
        == "sch:7:list:II:entry:2"
    )
    assert client.get("/api/meta").json()["latest_amendment"] == "106"
    assert client.get("/").status_code == 200
