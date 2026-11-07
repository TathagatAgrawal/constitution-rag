"""Retriever configurations that return a ranked list of provision ids.

Configurations are named so the evaluation can compare them (ablations):

- ``bm25``: keyword search only.
- ``lookup+bm25``: explicit references ("Article 19(1)(a)", "State List entry
  2", "42nd Amendment") are resolved deterministically and pinned to the top,
  then keyword results follow.
- ``lookup+bm25+aliases``: as above, with everyday terms ("Lok Sabha", "CAG")
  expanded to the Constitution's wording before keyword search.

Dense and hybrid configurations are added when an embedding model is available.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field

from constitution_rag.retrieval import aliases, lexical
from constitution_rag.retrieval.refparser import Reference, Resolver

CONFIGS = ("bm25", "lookup+bm25", "lookup+bm25+aliases")


@dataclass
class Result:
    """Ranked provisions for one query, plus the references found in it."""

    provisions: list[str]
    references: list[Reference] = field(default_factory=list)
    scores: list[float] = field(default_factory=list)


class Retriever:
    """Runs a named retrieval configuration against a corpus database."""

    def __init__(self, con: sqlite3.Connection, config: str = "lookup+bm25", k: int = 30) -> None:
        """Prepare the resolver and remember the configuration."""
        if config not in CONFIGS:
            raise ValueError(f"unknown config {config!r}; choose from {CONFIGS}")
        self.con = con
        self.config = config
        self.k = k
        self.resolver = Resolver(con)

    def retrieve(self, query: str) -> Result:
        """Return ranked provision ids for query."""
        ranked: list[str] = []
        scores: list[float] = []
        refs: list[Reference] = []
        if self.config.startswith("lookup"):
            refs = self.resolver.resolve_all(query)
            for ref in refs:
                if not ref.exists:
                    continue
                pinned = ref.related[:5] if ref.id and ref.id.startswith("amend:") else [ref.id]
                for pid in pinned:
                    if pid and pid not in ranked:
                        ranked.append(pid)
                        scores.append(float("inf"))
        text = aliases.expand(query) if "aliases" in self.config else query
        for hit in lexical.search(self.con, text, k=self.k):
            if hit.provision_id not in ranked:
                ranked.append(hit.provision_id)
                scores.append(hit.score)
        return Result(ranked, refs, scores)
