"""BM25 keyword search over chunks using SQLite FTS5.

Keyword search is strong on the Constitution's exact legal vocabulary ("habeas
corpus", "Concurrent List", "money bill") and needs no model or API.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass

# Column weights for bm25(): chunk_id (unindexed), heading, ref/breadcrumb, body.
WEIGHTS = (0.0, 3.0, 1.5, 1.0)

STOPWORDS = set(
    """a an the and or of to in on for by with as at from into is are was were be been being it its this that these
    those which who whom whose what when where why how does do did can could should would may might must shall will
    i me my we our you your he she they them his her their there here about any all some such not no nor than then
    so if under over per via also tell explain meaning mean means say says said given give under article articles
    constitution indian india please kindly according provision provisions""".split()
)
_TOKEN = re.compile(r"[A-Za-z]+(?:-[A-Za-z]+)*|\d+[A-Za-z]{0,3}")


@dataclass
class Hit:
    """One search result."""

    chunk_id: str
    provision_id: str
    unit_id: str
    score: float
    rank: int


def query_terms(query: str) -> list[str]:
    """Return the searchable terms of a natural-language query."""
    terms = []
    for tok in _TOKEN.findall(query):
        low = tok.lower()
        if low in STOPWORDS or (len(low) < 2 and not low.isdigit()):
            continue
        terms.append(low)
    return list(dict.fromkeys(terms))


def fts_expression(terms: list[str]) -> str:
    """Build an FTS5 MATCH expression that ORs quoted terms (safe from FTS syntax)."""
    return " OR ".join('"' + t.replace('"', "") + '"' for t in terms)


def search(con: sqlite3.Connection, query: str, k: int = 30, where: str = "", params: tuple = ()) -> list[Hit]:
    """Return the top-k chunks by BM25 for query, optionally filtered by a SQL clause on chunks (alias c)."""
    terms = query_terms(query)
    if not terms:
        return []
    sql = f"""
        SELECT c.chunk_id, c.provision_id, c.unit_id, bm25(chunks_fts, {", ".join(map(str, WEIGHTS))}) AS score
        FROM chunks_fts JOIN chunks c ON c.chunk_id = chunks_fts.chunk_id
        WHERE chunks_fts MATCH ? {("AND " + where) if where else ""}
        ORDER BY score LIMIT ?
    """
    rows = con.execute(sql, (fts_expression(terms), *params, k)).fetchall()
    return [Hit(r[0], r[1], r[2], -float(r[3]), i + 1) for i, r in enumerate(rows)]
