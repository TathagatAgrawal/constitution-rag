"""Structure-aware chunking of the provision tree.

Chunks follow the units the Constitution is cited by, so a retrieved chunk always
maps to a citable provision:

- a short Article / Schedule paragraph / form is one chunk;
- a long one is split into one chunk per clause (provisos and Explanations stay
  with the clause they qualify), and an over-long clause into its sub-clauses;
- every Schedule list entry is one chunk;
- each unit with amendment history also gets an ``amendment_note`` chunk written
  as plain sentences, so "when was 21A added?" can match words like "inserted".

Retrieval works on these small units; context assembly later expands to the
parent Article ("small-to-big").
"""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import asdict, dataclass

UNIT_KINDS = ("preamble", "article", "paragraph", "entry", "form", "appendix")
CONTAINER_KINDS = ("part", "chapter", "schedule", "schedule_part", "schedule_list")
# ~350 tokens at ~4 characters per token.
MAX_UNIT_CHARS = 1400
# Clauses beyond this are split into their sub-clauses (~500 tokens).
MAX_CLAUSE_CHARS = 2000
# Appendices are reference material without clause structure; window them.
WINDOW_CHARS = 1500


@dataclass
class Chunk:
    """One retrievable unit of text."""

    chunk_id: str
    provision_id: str
    unit_id: str
    level: str
    display_ref: str
    heading: str
    breadcrumb: str
    text: str
    embed_text: str
    token_est: int
    status: str
    has_pending: int
    verified: int
    part: str
    schedule: str
    amendment_nos: str  # JSON list
    ord: int


def _tokens(text: str) -> int:
    """Rough token estimate (characters / 4)."""
    return max(1, len(text) // 4)


class Chunker:
    """Builds chunks from a corpus database connection."""

    def __init__(self, con: sqlite3.Connection) -> None:
        """Load provisions and their amendment numbers into memory."""
        con.row_factory = sqlite3.Row
        self.rows = {r["id"]: dict(r) for r in con.execute("SELECT * FROM provisions ORDER BY ord")}
        self.children: dict[str, list[str]] = {}
        for r in self.rows.values():
            if r["parent_id"]:
                self.children.setdefault(r["parent_id"], []).append(r["id"])
        self.events: dict[str, list[dict]] = {}
        for r in con.execute(
            "SELECT pe.provision_id, e.* FROM provision_events pe JOIN events e ON e.id = pe.event_id ORDER BY e.page"
        ):
            self.events.setdefault(r["provision_id"], []).append(dict(r))

    def subtree_events(self, pid: str) -> list[dict]:
        """Return events linked to a provision or any descendant, de-duplicated."""
        out, seen, stack = [], set(), [pid]
        while stack:
            cur = stack.pop()
            for ev in self.events.get(cur, []):
                if ev["id"] not in seen:
                    seen.add(ev["id"])
                    out.append(ev)
            stack.extend(self.children.get(cur, []))
        return sorted(out, key=lambda e: (e["page"], e["id"]))

    def make(self, pid: str, unit_id: str, level: str, text: str, suffix: str = "") -> Chunk:
        """Create a chunk for provision pid with the given text."""
        r = self.rows[pid]
        unit = self.rows[unit_id]
        heading = unit["heading"]
        nos = sorted({e["amendment_no"] for e in self.subtree_events(pid) if e["amendment_no"]})
        embed = f"{r['breadcrumb']}\n{text}" if r["breadcrumb"] else text
        return Chunk(
            chunk_id=f"{pid}{suffix}",
            provision_id=pid,
            unit_id=unit_id,
            level=level,
            display_ref=r["display_ref"],
            heading=heading,
            breadcrumb=r["breadcrumb"],
            text=text,
            embed_text=embed,
            token_est=_tokens(embed),
            status=r["status"],
            has_pending=r["has_pending"],
            verified=r["verified"],
            part=r["part"],
            schedule=r["schedule"],
            amendment_nos=json.dumps(nos),
            ord=r["ord"],
        )

    def split_node(self, pid: str, unit_id: str, out: list[Chunk]) -> None:
        """Emit chunks for a long unit: its lead text, then each child (recursively if long)."""
        r = self.rows[pid]
        kids = self.children.get(pid, [])
        if r["text"]:
            out.append(self.make(pid, unit_id, "lead" if kids else r["kind"], r["text"], ":lead" if kids else ""))
        for kid in kids:
            k = self.rows[kid]
            if len(k["full_text"]) > MAX_CLAUSE_CHARS and self.children.get(kid):
                self.split_node(kid, unit_id, out)
            else:
                out.append(self.make(kid, unit_id, k["kind"], k["full_text"]))

    def amendment_note(self, unit_id: str, own_only: bool = False) -> Chunk | None:
        """Write a unit's amendment history as sentences, as its own chunk.

        Containers (Parts, Chapters, Schedules) use only their own events, e.g. the
        insertion of a whole Part, not every change inside it.
        """
        source = self.events.get(unit_id, []) if own_only else self.subtree_events(unit_id)
        events = [e for e in source if e["instrument"] or e["action"].startswith("pending")]
        if not events:
            return None
        r = self.rows[unit_id]
        verbs = {
            "inserted": "was inserted by",
            "substituted": "was substituted by",
            "omitted": "was omitted by",
            "renumbered": "was renumbered by",
            "repealed": "was repealed by",
            "pending_substituted": "is to be substituted (not yet in force) by",
            "pending_omitted": "is to be omitted (not yet in force) by",
            "pending_renumbered": "is to be renumbered (not yet in force) by",
        }
        sentences = []
        for e in events:
            verb = verbs.get(e["action"], "was changed by")
            when = (
                f" with effect from {e['wef']}"
                if e["wef"]
                else (" (not yet in force)" if e["effect"] == "not_in_force" else "")
            )
            instrument = e["instrument"] or "an amending instrument"
            section = f", {e['section']}" if e["section"] else ""
            sentences.append(f"Text in {r['display_ref']} {verb} the {instrument}{section}{when}.")
        text = " ".join(dict.fromkeys(sentences))
        return self.make(unit_id, unit_id, "amendment_note", text, ":amendments")

    def chunks(self) -> list[Chunk]:
        """Return all chunks in document order."""
        out: list[Chunk] = []
        for pid, r in self.rows.items():
            if r["kind"] in CONTAINER_KINDS:
                if note := self.amendment_note(pid, own_only=True):
                    out.append(note)
                continue
            if r["kind"] not in UNIT_KINDS:
                continue
            full = r["full_text"] or r["text"]
            if r["kind"] == "appendix":
                for i, piece in enumerate(_windows(full, WINDOW_CHARS)):
                    out.append(self.make(pid, pid, "appendix", piece, f":w{i}"))
                continue
            if not full and r["status"] == "omitted":
                full = f"{r['display_ref']} ({r['heading']}) has been omitted."
            if len(full) <= MAX_UNIT_CHARS or not self.children.get(pid):
                out.append(self.make(pid, pid, r["kind"], full))
            else:
                self.split_node(pid, pid, out)
            if note := self.amendment_note(pid):
                out.append(note)
        return out


def _windows(text: str, size: int) -> list[str]:
    """Split text into roughly size-character windows at sentence boundaries."""
    sentences = re.split(r"(?<=[.;:])\s+", text)
    out, cur = [], ""
    for s in sentences:
        if cur and len(cur) + len(s) > size:
            out.append(cur)
            cur = s
        else:
            cur = f"{cur} {s}".strip()
    if cur:
        out.append(cur)
    return out


def write_chunks(con: sqlite3.Connection, chunks: list[Chunk]) -> None:
    """Create the chunks table and the FTS5 (BM25) index over it."""
    con.executescript(
        """
        DROP TABLE IF EXISTS chunks;
        DROP TABLE IF EXISTS chunks_fts;
        CREATE TABLE chunks (
            chunk_id TEXT PRIMARY KEY, provision_id TEXT NOT NULL, unit_id TEXT NOT NULL, level TEXT NOT NULL,
            display_ref TEXT NOT NULL, heading TEXT NOT NULL, breadcrumb TEXT NOT NULL, text TEXT NOT NULL,
            embed_text TEXT NOT NULL, token_est INTEGER NOT NULL, status TEXT NOT NULL, has_pending INTEGER NOT NULL,
            verified INTEGER NOT NULL, part TEXT NOT NULL, schedule TEXT NOT NULL, amendment_nos TEXT NOT NULL,
            ord INTEGER NOT NULL
        );
        CREATE INDEX chunks_unit ON chunks(unit_id);
        -- Porter stemming so "amend", "amended", "amendment" match each other.
        CREATE VIRTUAL TABLE chunks_fts USING fts5(
            chunk_id UNINDEXED, heading, ref, body, tokenize = 'porter unicode61'
        );
        """
    )
    rows = [asdict(c) for c in chunks]
    cols = list(rows[0])
    con.executemany(
        f"INSERT INTO chunks ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
        [tuple(r[c] for c in cols) for r in rows],
    )
    con.executemany(
        "INSERT INTO chunks_fts (chunk_id, heading, ref, body) VALUES (?, ?, ?, ?)",
        [(c.chunk_id, c.heading, f"{c.display_ref} {c.breadcrumb}", c.text) for c in chunks],
    )
    con.commit()
