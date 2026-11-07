"""Retriever configurations that return a ranked list of provision ids.

Configurations are named so the evaluation can compare them (ablations):

- ``bm25``: keyword search only.
- ``lookup+bm25``: explicit references ("Article 19(1)(a)", "State List entry
  2", "42nd Amendment") are resolved deterministically and pinned to the top,
  then keyword results follow.
- ``lookup+bm25+aliases``: as above, with everyday terms ("Lok Sabha", "CAG")
  expanded to the Constitution's wording before keyword search.
- ``dense`` / ``lookup+dense``: embedding search (configured model), without and
  with reference lookup.
- ``hybrid``: reference lookup, then keyword (with aliases) and embedding results
  merged by reciprocal rank fusion (RRF): each list contributes 1 / (k + rank).
- ``lookup+dense+rerank`` / ``hybrid+rerank``: the first stage's top candidates
  are re-scored by a cross-encoder; exact references stay pinned on top.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field

import numpy as np

from constitution_rag.retrieval import aliases, lexical
from constitution_rag.retrieval.refparser import Reference, Resolver

CONFIGS = (
    "bm25",
    "lookup+bm25",
    "lookup+bm25+aliases",
    "dense",
    "lookup+dense",
    "hybrid",
    "lookup+dense+rerank",
    "hybrid+rerank",
)
DENSE_CONFIGS = {"dense", "lookup+dense", "hybrid", "lookup+dense+rerank", "hybrid+rerank"}
RERANK_CONFIGS = {"lookup+dense+rerank", "hybrid+rerank"}


@dataclass
class Result:
    """Ranked provisions for one query, plus the references found in it."""

    provisions: list[str]
    references: list[Reference] = field(default_factory=list)
    scores: list[float] = field(default_factory=list)
    top_rerank_score: float | None = None
    rerank_seconds: float = 0.0


class DenseSearcher:
    """Embedding search: query vectors (cached) against the chunk index."""

    def __init__(self, con: sqlite3.Connection, cfg, embedder=None) -> None:
        """Load the chunk index; the embedder is created lazily on the first cache miss."""
        from constitution_rag.retrieval.dense import DenseIndex, vector_cache

        self.cfg = cfg
        self.cache = vector_cache(cfg)
        self.index = DenseIndex.load(con, self.cache, cfg.models.embeddings.document_task_type)
        self._embedder = embedder
        self._vectors: dict[str, np.ndarray] = {}

    def _get_embedder(self):
        """Create the configured embedder on first use."""
        if self._embedder is None:
            from constitution_rag.retrieval.dense import make_embedder

            self._embedder = make_embedder(self.cfg)
        return self._embedder

    def prefetch(self, queries: list[str]) -> None:
        """Embed many queries in batches (and cache them) before searching."""
        from constitution_rag.retrieval.dense import embed_texts, text_key

        emb = self.cfg.models.embeddings
        todo = [q for q in dict.fromkeys(queries) if q not in self._vectors]
        if not todo:
            return
        keys = [text_key(emb.query_task_type, q) for q in todo]
        cached = self.cache.get_many(keys)
        embedder = None if all(k in cached for k in keys) else self._get_embedder()
        found, report = embed_texts(todo, emb.query_task_type, self.cache, embedder, emb.batch_size)
        if not report.complete:
            raise RuntimeError(f"could not embed queries: {report.stopped_for_quota}")
        self._vectors.update({q: found[k] for q, k in zip(todo, keys, strict=True)})

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        """Return the top-k (chunk_id, similarity) for a query."""
        self.prefetch([query])
        return self.index.search(self._vectors[query], k)


def rrf(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """Fuse ranked lists with reciprocal rank fusion; returns (item, score) best first."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, 1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: -x[1])


class Retriever:
    """Runs a named retrieval configuration against a corpus database."""

    def __init__(
        self,
        con: sqlite3.Connection,
        config: str = "lookup+bm25+aliases",
        k: int = 30,
        dense: DenseSearcher | None = None,
        rrf_k: int = 60,
        reranker=None,
        rerank_candidates: int = 40,
    ) -> None:
        """Prepare the resolver and, where the config needs them, dense search and reranking."""
        if config not in CONFIGS:
            raise ValueError(f"unknown config {config!r}; choose from {CONFIGS}")
        if config in DENSE_CONFIGS and dense is None:
            raise ValueError(f"config {config!r} needs a DenseSearcher")
        if config in RERANK_CONFIGS and reranker is None:
            raise ValueError(f"config {config!r} needs a reranker")
        self.reranker = reranker
        self.rerank_candidates = rerank_candidates
        self.con = con
        self.config = config
        self.k = k
        self.dense = dense
        self.rrf_k = rrf_k
        self.resolver = Resolver(con)
        self.chunk_provision = dict(con.execute("SELECT chunk_id, provision_id FROM chunks").fetchall())
        self.chunk_passage = {
            r[0]: f"{r[1]} — {r[2]}\n{r[3]}" if r[2] else f"{r[1]}\n{r[3]}"
            for r in con.execute("SELECT chunk_id, display_ref, heading, text FROM chunks")
        }

    def _bm25_chunks(self, query: str) -> list[str]:
        """Keyword results (chunk ids), with alias expansion where configured."""
        text = aliases.expand(query) if ("aliases" in self.config or self.config.startswith("hybrid")) else query
        return [h.chunk_id for h in lexical.search(self.con, text, k=self.k)]

    def _dense_chunks(self, query: str) -> list[str]:
        """Embedding results (chunk ids); more of them when they feed the reranker."""
        k = max(self.k, self.rerank_candidates) if self.config in RERANK_CONFIGS else self.k
        return [cid for cid, _ in self.dense.search(query, k)]

    def retrieve(self, query: str) -> Result:
        """Return ranked provision ids for query."""
        ranked: list[str] = []
        scores: list[float] = []
        refs: list[Reference] = []
        if self.config.startswith("lookup") or self.config.startswith("hybrid"):
            refs = self.resolver.resolve_all(query)
            for ref in refs:
                if not ref.exists:
                    continue
                pinned = ref.related[:5] if ref.id and ref.id.startswith("amend:") else [ref.id]
                for pid in pinned:
                    if pid and pid not in ranked:
                        ranked.append(pid)
                        scores.append(float("inf"))
        top_rerank, rerank_seconds = None, 0.0
        if self.config.startswith("hybrid"):
            fused = rrf([self._bm25_chunks(query), self._dense_chunks(query)], self.rrf_k)
        elif self.config in ("dense", "lookup+dense", "lookup+dense+rerank"):
            fused = [(c, 1.0 / (self.rrf_k + i)) for i, c in enumerate(self._dense_chunks(query), 1)]
        else:
            fused = [
                (h.chunk_id, h.score)
                for h in lexical.search(
                    self.con, aliases.expand(query) if "aliases" in self.config else query, k=self.k
                )
            ]
        if self.config in RERANK_CONFIGS:
            candidates = [c for c, _ in fused[: self.rerank_candidates]]
            rerank_scores = self.reranker.score(query, [self.chunk_passage[c] for c in candidates])
            fused = sorted(zip(candidates, rerank_scores, strict=True), key=lambda x: -x[1])
            top_rerank = fused[0][1] if fused else None
            rerank_seconds = self.reranker.last.seconds
        for chunk_id, score in fused:
            pid = self.chunk_provision[chunk_id]
            if pid not in ranked:
                ranked.append(pid)
                scores.append(score)
        return Result(ranked, refs, scores, top_rerank, rerank_seconds)
