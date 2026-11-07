"""FastAPI application: the JSON API and the static web UI.

Models (embedder, reranker) and the corpus are loaded once at start-up. Answering
holds a lock so the local models are used by one request at a time.
"""

from __future__ import annotations

import logging
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from constitution_rag import config, store
from constitution_rag.answer.pipeline import Answerer
from constitution_rag.answer.schema import AnswerResponse
from constitution_rag.corpus import Corpus, human_date, ordinal
from constitution_rag.llm.cascade import Cascade
from constitution_rag.llm.quota import QuotaLedger
from constitution_rag.retrieval.retriever import DENSE_CONFIGS, RERANK_CONFIGS, DenseSearcher, Retriever

log = logging.getLogger("constitution_rag.api")
WEB_DIR = Path(__file__).resolve().parent.parent / "web"


class State:
    """Objects shared by all requests."""

    cfg: config.Settings
    corpus: Corpus
    answerer: Answerer
    search: Retriever
    lock = threading.Lock()


state = State()


def _load() -> None:
    """Load config, corpus, retrieval models and the generator cascade."""
    cfg = config.settings()
    con = store.connect(Path(cfg.corpus.database))
    corpus = Corpus(con)
    name = cfg.retrieval.default_config
    dense = DenseSearcher(con, cfg) if name in DENSE_CONFIGS else None
    reranker = None
    if name in RERANK_CONFIGS:
        from constitution_rag.retrieval.rerank import CrossEncoderReranker

        reranker = CrossEncoderReranker(cfg)
    retriever = Retriever(
        con,
        name,
        k=cfg.retrieval.bm25_top_k,
        dense=dense,
        rrf_k=cfg.retrieval.fusion.rrf_k,
        reranker=reranker,
        rerank_candidates=cfg.reranking.candidates_in,
    )
    state.cfg = cfg
    state.corpus = corpus
    state.search = Retriever(con, "lookup+bm25+aliases")
    state.answerer = Answerer(cfg, corpus, retriever, Cascade(cfg, QuotaLedger(cfg)), cfg.serving.answer_cache_size)
    log.info("loaded corpus %s with retrieval config %s", corpus.edition, name)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models before serving."""
    _load()
    yield


app = FastAPI(title="Anuchhed API", lifespan=lifespan)


class AskRequest(BaseModel):
    """A question from the UI."""

    question: str = Field(min_length=2, max_length=1000)


@app.post("/api/ask", response_model=AnswerResponse)
def ask(req: AskRequest) -> AnswerResponse:
    """Answer a question with verified citations."""
    with state.lock:
        return state.answerer.ask(req.question)


def _event(e: dict, provision_id: str) -> dict:
    """Shape an amendment event for the UI, with the provision it is attached to."""
    return {
        "id": e["id"],
        "provision_id": provision_id,
        "action": e["action"],
        "instrument": e["instrument"],
        "amendment": ordinal(e["amendment_no"]) if e["amendment_no"] else "",
        "section": e["section"],
        "when": human_date(e["wef"]),
        "effect": e["effect"],
        "text": e["text"],
    }


@app.get("/api/provisions/{pid}")
def provision(pid: str) -> dict:
    """Return a provision's unit (Article/entry) with its clause tree, history and navigation."""
    c = state.corpus
    if c.get(pid) is None:
        raise HTTPException(404, f"No provision {pid!r}")
    row = c.get(pid)
    unit = pid if row["kind"] in ("part", "chapter", "schedule", "schedule_part", "schedule_list") else c.unit_of(pid)
    urow = c.get(unit)
    prev_id, next_id = (
        c.neighbours(unit)
        if urow["kind"] not in ("part", "chapter", "schedule", "schedule_part", "schedule_list")
        else (None, None)
    )
    source_url = c.meta.get("source_url", "")
    page = urow["page_start"] + 1
    last_page = max(c.get(n)["page_end"] for n in _subtree_ids(unit)) + 1
    return {
        "focus": pid,
        "focus_ref": row["display_ref"],
        "unit": c.source(unit).model_dump(),
        "tree": c.tree(unit),
        "units": c._units_under(unit)
        if urow["kind"] in ("part", "chapter", "schedule", "schedule_part", "schedule_list")
        else [],
        "events": _unit_events(unit),
        "pages": [page, last_page],
        "pdf_url": f"{source_url}#page={page}" if source_url else "",
        "prev": {"id": prev_id, "display_ref": c.get(prev_id)["display_ref"]} if prev_id else None,
        "next": {"id": next_id, "display_ref": c.get(next_id)["display_ref"]} if next_id else None,
    }


def _subtree_ids(pid: str) -> list[str]:
    """Return pid and all its descendants."""
    out, stack = [], [pid]
    while stack:
        cur = stack.pop()
        out.append(cur)
        stack += state.corpus.children.get(cur, [])
    return out


def _unit_events(unit: str) -> list[dict]:
    """Return every event in a unit's subtree, tagged with its provision, in page order."""
    c = state.corpus
    out, seen, stack = [], set(), [unit]
    while stack:
        pid = stack.pop(0)
        for eid in c.links.get(pid, []):
            if eid not in seen:
                seen.add(eid)
                out.append(_event(c.events[eid], pid))
        stack += c.children.get(pid, [])
    return sorted(out, key=lambda e: (c.events[e["id"]]["page"], e["id"]))


@app.get("/api/contents")
def contents() -> list[dict]:
    """Return the table of contents."""
    return state.corpus.contents()


@app.get("/api/search")
def search(q: str) -> dict:
    """Resolve references and keyword-search provisions (no language model)."""
    res = state.search.retrieve(q)
    refs = [{"text": r.mention.raw, "exists": r.exists, "id": r.id, "note": r.note} for r in res.references]
    hits = [state.corpus.source(pid).model_dump() for pid in res.provisions[:10] if state.corpus.get(pid)]
    return {"references": refs, "results": hits}


@app.get("/api/meta")
def meta() -> dict:
    """Return edition and model information for the footer."""
    c, cfg = state.corpus, state.cfg
    return {
        "edition": c.edition,
        "edition_human": human_date(c.edition),
        "latest_amendment": c.meta.get("latest_amendment"),
        "source_title": c.meta.get("title"),
        "source_url": c.meta.get("source_url"),
        "retrieval": cfg.retrieval.default_config,
        "generator": cfg.models.generator.model,
    }


@app.get("/healthz")
def healthz() -> dict:
    """Liveness check."""
    return {"ok": True}


app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")


@app.get("/")
def index() -> FileResponse:
    """Serve the single-page UI."""
    return FileResponse(WEB_DIR / "index.html")
