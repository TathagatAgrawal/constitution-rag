"""SQLite corpus database: provisions, amendment events and build metadata.

The database is the single artefact the serving app reads. It is built offline,
named by edition, and never modified in place.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable
from dataclasses import asdict
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE provisions (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    number TEXT NOT NULL,
    display_ref TEXT NOT NULL,
    heading TEXT NOT NULL,
    breadcrumb TEXT NOT NULL,
    text_marked TEXT NOT NULL,      -- own text with {^page.n} footnote markers
    text TEXT NOT NULL,             -- own text, markers removed
    full_text TEXT NOT NULL,        -- own text plus all descendants, in order
    parent_id TEXT,
    ord INTEGER NOT NULL,
    depth INTEGER NOT NULL,
    part TEXT NOT NULL,
    chapter TEXT NOT NULL,
    grp TEXT NOT NULL,
    schedule TEXT NOT NULL,
    page_start INTEGER NOT NULL,
    page_end INTEGER NOT NULL,
    status TEXT NOT NULL,           -- in_force | omitted
    has_pending INTEGER NOT NULL,   -- an enacted change to it is not yet in force
    verified INTEGER NOT NULL DEFAULT 1
);
CREATE INDEX provisions_parent ON provisions(parent_id);
CREATE INDEX provisions_kind_number ON provisions(kind, number);
CREATE TABLE events (
    id TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    page INTEGER NOT NULL,
    action TEXT NOT NULL,
    instrument TEXT NOT NULL,
    instrument_kind TEXT NOT NULL,
    amendment_no INTEGER,
    section TEXT NOT NULL,
    wef TEXT,
    effect TEXT NOT NULL,
    replaced TEXT NOT NULL,
    text TEXT NOT NULL,
    raw TEXT NOT NULL,
    garbled INTEGER NOT NULL,
    struck_down INTEGER NOT NULL
);
CREATE INDEX events_amendment ON events(amendment_no);
CREATE TABLE provision_events (
    provision_id TEXT NOT NULL REFERENCES provisions(id),
    event_id TEXT NOT NULL REFERENCES events(id),
    PRIMARY KEY (provision_id, event_id)
);
CREATE INDEX provision_events_event ON provision_events(event_id);
"""


def write(
    path: Path,
    meta: dict[str, str],
    provisions: Iterable[dict[str, Any]],
    events: Iterable[Any],
    links: Iterable[tuple[str, str]],
) -> None:
    """Create a fresh database at path with the given rows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.unlink(missing_ok=True)
    con = sqlite3.connect(tmp)
    try:
        con.executescript(SCHEMA)
        con.executemany("INSERT INTO meta VALUES (?, ?)", meta.items())
        rows = list(provisions)
        if rows:
            cols = list(rows[0])
            con.executemany(
                f"INSERT INTO provisions ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                [tuple(r[c] for c in cols) for r in rows],
            )
        ev_rows = [asdict(e) for e in events]
        if ev_rows:
            cols = list(ev_rows[0])
            con.executemany(
                f"INSERT INTO events ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                [tuple(r[c] for c in cols) for r in ev_rows],
            )
        con.executemany("INSERT OR IGNORE INTO provision_events VALUES (?, ?)", links)
        con.commit()
    finally:
        con.close()
    tmp.replace(path)


def connect(path: Path) -> sqlite3.Connection:
    """Open a corpus database read-only with dict-like rows."""
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True, check_same_thread=False)
    con.row_factory = sqlite3.Row
    return con


def dump_json(obj: Any, path: Path) -> None:
    """Write obj as pretty JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")
