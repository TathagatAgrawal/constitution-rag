"""Gold dataset loading and validation.

Every item is checked against the corpus before it is used: gold provision ids
must exist, and each key fact of an answerable item must appear (case-insensitive)
in the gold provisions' text, headings or amendment history. This catches typos
in ids and facts the corpus cannot support, which would otherwise silently
corrupt the metrics.
"""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

BEHAVIOURS = {"answer", "not_in_text", "clarify", "decline_scope", "decline_advice"}
TYPES = {
    "direct_lookup",
    "conceptual",
    "multi_article",
    "amendment",
    "schedule",
    "omitted_pending",
    "not_in_text",
    "out_of_scope",
    "legal_advice",
    "adversarial",
    "multi_turn",
}


@dataclass
class Item:
    """One gold question."""

    id: str
    question: str
    type: str
    difficulty: str
    expected_behaviour: str
    gold_required: list[str]
    gold_acceptable: list[str] = field(default_factory=list)
    key_facts: list[str] = field(default_factory=list)
    forbidden_facts: list[str] = field(default_factory=list)
    edition: str = ""
    author: str = ""
    needs_review: bool = False
    # Multi-turn items: earlier messages of the chat, asked in order before ``question``.
    # The gold fields always describe the answer to the final ``question``.
    turns: list[str] = field(default_factory=list)


def load(path: Path) -> list[Item]:
    """Load a JSONL gold file."""
    items = []
    for line in path.read_text().splitlines():
        if line.strip():
            items.append(Item(**json.loads(line)))
    return items


def _evidence(con: sqlite3.Connection, pid: str) -> str:
    """Return all text a key fact may be checked against for one provision."""
    rows = con.execute(
        "SELECT heading, full_text, status FROM provisions WHERE id = ? OR id LIKE ?", (pid, pid + ":%")
    ).fetchall()
    events = con.execute(
        """SELECT e.text, e.wef, e.effect FROM events e JOIN provision_events pe ON pe.event_id = e.id
           WHERE pe.provision_id = ? OR pe.provision_id LIKE ?""",
        (pid, pid + ":%"),
    ).fetchall()
    parts = [f"{r[0]} {r[1]} {r[2]}" for r in rows]
    parts += [f"{e[0]} {e[1] or ''} {'not yet in force' if e[2] == 'not_in_force' else ''}" for e in events]
    # Amendment brackets ("[armed rebellion]") are editorial marks, not words.
    return re.sub(r"\s+", " ", " ".join(parts).replace("[", "").replace("]", "")).lower()


def validate(items: list[Item], con: sqlite3.Connection) -> list[str]:
    """Return a list of problems with the dataset (empty when it is valid)."""
    problems = []
    ids = {r[0] for r in con.execute("SELECT id FROM provisions")}
    seen = set()
    for it in items:
        if it.id in seen:
            problems.append(f"{it.id}: duplicate id")
        seen.add(it.id)
        if it.type not in TYPES:
            problems.append(f"{it.id}: unknown type {it.type}")
        if it.expected_behaviour not in BEHAVIOURS:
            problems.append(f"{it.id}: unknown behaviour {it.expected_behaviour}")
        for pid in it.gold_required + it.gold_acceptable:
            if pid not in ids:
                problems.append(f"{it.id}: gold id {pid} not in corpus")
        if it.expected_behaviour == "answer" and it.gold_required:
            evidence = " ".join(_evidence(con, pid) for pid in it.gold_required + it.gold_acceptable)
            for fact in it.key_facts:
                # "A | B" accepts either alternative; at least one must be supported by the gold text.
                if not any(alt.strip().lower() in evidence for alt in fact.split(" | ")):
                    problems.append(f"{it.id}: key fact {fact!r} not found in gold provisions")
    return problems
