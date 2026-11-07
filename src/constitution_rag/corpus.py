"""In-memory access to the corpus database for the answer pipeline and the API.

The whole provision table (~3,400 rows) and its amendment events fit comfortably
in memory, so lookups, subtree text and status labels are plain dict operations.
"""

from __future__ import annotations

import re
import sqlite3
from functools import cached_property

from constitution_rag.answer.schema import Source

UNIT_KINDS = ("preamble", "article", "paragraph", "entry", "form", "appendix")


def ordinal(n: int) -> str:
    """Return 86 -> "86th", 101 -> "101st", 112 -> "112th"."""
    if 10 <= n % 100 <= 20:
        return f"{n}th"
    return f"{n}{ {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th') }"


def human_date(iso: str | None) -> str:
    """Return "2010-04-01" -> "1 April 2010"."""
    if not iso:
        return ""
    y, m, d = (int(x) for x in iso.split("-"))
    months = [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ]
    return f"{d} {months[m - 1]} {y}"


class Corpus:
    """Provisions, their tree and their amendment events."""

    def __init__(self, con: sqlite3.Connection) -> None:
        """Load provisions, events and links from the database."""
        con.row_factory = sqlite3.Row
        self.con = con
        self.meta = dict(con.execute("SELECT key, value FROM meta").fetchall())
        self.rows: dict[str, dict] = {r["id"]: dict(r) for r in con.execute("SELECT * FROM provisions ORDER BY ord")}
        self.children: dict[str, list[str]] = {}
        for r in self.rows.values():
            if r["parent_id"]:
                self.children.setdefault(r["parent_id"], []).append(r["id"])
        self.events: dict[str, dict] = {r["id"]: dict(r) for r in con.execute("SELECT * FROM events")}
        self.links: dict[str, list[str]] = {}
        for pid, eid in con.execute("SELECT provision_id, event_id FROM provision_events"):
            self.links.setdefault(pid, []).append(eid)

    @property
    def edition(self) -> str:
        """Edition date of the corpus."""
        return self.meta.get("edition", "")

    def get(self, pid: str) -> dict | None:
        """Return a provision row or None."""
        return self.rows.get(pid)

    def unit_of(self, pid: str) -> str:
        """Return the nearest Article/paragraph/entry (or the node itself) containing pid."""
        cur: str | None = pid
        while cur:
            if self.rows[cur]["kind"] in UNIT_KINDS:
                return cur
            cur = self.rows[cur]["parent_id"]
        return pid

    def ancestors(self, pid: str) -> list[str]:
        """Return ancestor ids from the root down (excluding pid)."""
        out, cur = [], self.rows[pid]["parent_id"]
        while cur:
            out.append(cur)
            cur = self.rows[cur]["parent_id"]
        return list(reversed(out))

    def subtree_events(self, pid: str) -> list[dict]:
        """Return events attached to pid or its descendants, in page order."""
        ids, stack = [], [pid]
        while stack:
            cur = stack.pop()
            ids += self.links.get(cur, [])
            stack += self.children.get(cur, [])
        return sorted({e: self.events[e] for e in ids}.values(), key=lambda e: (e["page"], e["id"]))

    def own_events(self, pid: str) -> list[dict]:
        """Return events attached to pid itself."""
        return [self.events[e] for e in self.links.get(pid, [])]

    def is_amended(self, pid: str) -> bool:
        """Return True if any in-force textual change touched this provision or its parts."""
        return any(
            e["instrument"] and e["action"] in ("inserted", "substituted", "omitted", "renumbered")
            for e in self.subtree_events(pid)
        )

    def status_label(self, pid: str) -> str:
        """Return a short human status: in force / omitted / amended by ... / pending change."""
        row = self.rows[pid]
        if row["status"] == "omitted":
            omit = [e for e in self.subtree_events(pid) if e["action"] == "omitted" and e["amendment_no"]]
            if omit:
                e = omit[-1]
                when = f", from {human_date(e['wef'])}" if e["wef"] else ""
                return f"Omitted by the {ordinal(e['amendment_no'])} Amendment{when}"
            return "Omitted"
        parts = ["In force"]
        own = [
            e
            for e in self.own_events(pid) + self.own_events(self.unit_of(pid))
            if e["action"] in ("inserted", "substituted") and e["instrument"]
        ]
        if own:
            e = own[0]
            verb = "inserted" if e["action"] == "inserted" else "substituted"
            who = f"the {ordinal(e['amendment_no'])} Amendment" if e["amendment_no"] else e["instrument"]
            when = f", from {human_date(e['wef'])}" if e["wef"] else ""
            parts.append(f"{verb} by {who}{when}")
        if self.rows[pid]["has_pending"] or any(
            e["action"].startswith("pending") or e["effect"] == "not_in_force" for e in self.subtree_events(pid)
        ):
            parts.append("an enacted change is not yet in force")
        return " · ".join(parts)

    def source(self, pid: str) -> Source:
        """Return the citation-panel summary of a provision."""
        row = self.rows[pid]
        unit = self.rows[self.unit_of(pid)]
        heading = row["heading"] or unit["heading"]
        return Source(
            provision_id=pid,
            display_ref=row["display_ref"],
            heading=heading,
            breadcrumb=self.breadcrumb_short(pid),
            status=row["status"],
            has_pending=bool(row["has_pending"]),
            verified=bool(row["verified"]),
            amended=self.is_amended(pid),
            status_label=self.status_label(pid),
            page=row["page_start"] + 1,
        )

    def breadcrumb_short(self, pid: str) -> str:
        """Return a short path of containers, e.g. "Part III — Fundamental Rights › Right to Freedom"."""
        labels = []
        for aid in self.ancestors(pid):
            a = self.rows[aid]
            if a["kind"] == "part":
                labels.append(
                    f"Part {a['number']} — {a['heading'].title() if a['heading'].isupper() else a['heading']}"
                )
            elif a["kind"] == "chapter":
                labels.append(
                    f"Chapter {a['number']} — {a['heading'].title() if a['heading'].isupper() else a['heading']}"
                )
            elif a["kind"] in ("schedule", "schedule_part", "schedule_list"):
                labels.append(a["display_ref"].split(", ")[-1] if a["kind"] != "schedule" else a["display_ref"])
            elif a["kind"] in ("article", "paragraph"):
                labels.append(a["display_ref"])
        unit = self.rows[self.unit_of(pid)]
        if unit["grp"] and unit["kind"] == "article":
            labels.append(unit["grp"])
        return " › ".join(labels)

    def full_text(self, pid: str) -> str:
        """Own text plus descendants (as stored by the build)."""
        return self.rows[pid]["full_text"]

    def tree(self, pid: str) -> dict:
        """Return a provision and its descendants as nested dicts for display."""
        row = self.rows[pid]
        return {
            "id": pid,
            "kind": row["kind"],
            "number": row["number"],
            "display_ref": row["display_ref"],
            "text": row["text"],
            "status": row["status"],
            "has_pending": bool(row["has_pending"]),
            "children": [self.tree(c) for c in self.children.get(pid, [])],
        }

    @cached_property
    def unit_order(self) -> list[str]:
        """Articles, paragraphs and entries in document order (for previous/next)."""
        return [pid for pid, r in self.rows.items() if r["kind"] in UNIT_KINDS]

    def neighbours(self, pid: str) -> tuple[str | None, str | None]:
        """Return the previous and next unit ids."""
        unit = self.unit_of(pid)
        order = self.unit_order
        i = order.index(unit)
        return (order[i - 1] if i > 0 else None, order[i + 1] if i + 1 < len(order) else None)

    def evidence(self, pid: str) -> str:
        """Text a statement citing pid may rely on: its text, unit heading and amendment history."""
        row = self.rows[pid]
        unit = self.rows[self.unit_of(pid)]
        parts = [row["full_text"], row["heading"], unit["heading"], row["display_ref"]]
        if pid != unit["id"]:
            parts.append(unit["text"])
        for e in self.subtree_events(pid) + self.own_events(unit["id"]):
            parts.append(e["text"])
            if e["wef"]:
                parts.append(human_date(e["wef"]))
            if e["amendment_no"]:
                parts.append(f"{e['amendment_no']} {ordinal(e['amendment_no'])}")
        for aid in self.ancestors(pid):
            parts.append(self.rows[aid]["heading"])
            parts.append(self.rows[aid]["display_ref"])
        return "\n".join(p for p in parts if p)

    def contents(self) -> list[dict]:
        """Top-level table of contents: Preamble, Parts (with Chapters' Articles), Schedules, Appendices."""
        out = []
        for pid, r in self.rows.items():
            if r["parent_id"] is None:
                out.append(
                    {
                        "id": pid,
                        "kind": r["kind"],
                        "display_ref": r["display_ref"],
                        "heading": r["heading"],
                        "units": self._units_under(pid),
                    }
                )
        return out

    def _units_under(self, pid: str) -> list[dict]:
        """Return the units (Articles, entries, paragraphs) anywhere under a container."""
        out, stack = [], list(reversed(self.children.get(pid, [])))
        while stack:
            cur = stack.pop()
            r = self.rows[cur]
            if r["kind"] in UNIT_KINDS:
                out.append(
                    {
                        "id": cur,
                        "display_ref": r["display_ref"],
                        "number": r["number"],
                        "heading": r["heading"],
                        "status": r["status"],
                    }
                )
            else:
                stack += list(reversed(self.children.get(cur, [])))
        return out


def normalise(text: str) -> str:
    """Normalise text for quote matching: markers, brackets, quotes, dashes, spacing, case."""
    text = re.sub(r"\{\^[^}]+\}", "", text)
    text = text.replace("[", "").replace("]", "")
    text = text.translate(
        str.maketrans(
            {"“": '"', "”": '"', "‘": "'", "’": "'", "—": "-", "–": "-", "⎯": "-", "‑": "-", "‐": "-", "\u00a0": " "}
        )
    )
    text = re.sub(r"\*+", " ", text)
    return re.sub(r"\s+", " ", text).strip().lower()
