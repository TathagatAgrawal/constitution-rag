"""Deterministic parsing and resolution of explicit references in a question.

"What does Article 19(1)(a) say?" should never depend on embeddings: the reference
is parsed with regular expressions and fetched by id. References to provisions
that do not exist ("Article 400", "Article 21C") are detected here, so the model
is never asked to talk about an invented Article.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass, field

from constitution_rag.ingest.footnotes import ordinal_to_int

_ORD_WORDS = [
    "first",
    "second",
    "third",
    "fourth",
    "fifth",
    "sixth",
    "seventh",
    "eighth",
    "ninth",
    "tenth",
    "eleventh",
    "twelfth",
]
_ROMAN = {
    "i": 1,
    "ii": 2,
    "iii": 3,
    "iv": 4,
    "v": 5,
    "vi": 6,
    "vii": 7,
    "viii": 8,
    "ix": 9,
    "x": 10,
    "xi": 11,
    "xii": 12,
}
_TO_ROMAN = {v: k.upper() for k, v in _ROMAN.items()} | {
    13: "XIII",
    14: "XIV",
    15: "XV",
    16: "XVI",
    17: "XVII",
    18: "XVIII",
    19: "XIX",
    20: "XX",
    21: "XXI",
    22: "XXII",
}

_NUM = r"(\d{1,3})(?:\s?-\s?([A-Za-z]{1,2})|([A-Za-z]{1,2}))?(?![A-Za-z])"
_PATH = r"((?:\s?\(\s?[0-9A-Za-z]{1,4}\s?\))*)"
_ARTICLE = re.compile(
    r"\b(?:articles?|arts?\.?|anuchhed)\s*"
    + _NUM
    + _PATH
    + r"((?:\s*(?:,|and|&|or|to|vs\.?|versus)\s*"
    + r"\d{1,3}(?:-?[A-Za-z]{1,2})?(?![A-Za-z])"
    + _PATH
    + r")*)",
    re.I,
)
_HINDI_ARTICLE = re.compile(r"अनुच्छेद\s*" + _NUM + _PATH)
_MORE = re.compile(r"(,|and|&|or|to|vs\.?|versus)\s*" + _NUM + _PATH, re.I)
_CLAUSE_OF = re.compile(
    r"\b(sub-clause|clause)\s*\(\s?([0-9A-Za-z]{1,4})\s?\)\s+of\s+(?:clause\s*\(\s?(\d{1,2}[A-Za-z]?)\s?\)\s+of\s+)?"
    r"article\s+" + _NUM,
    re.I,
)
_SCHEDULE = re.compile(
    r"\b(" + "|".join(_ORD_WORDS) + r"|\d{1,2}(?:st|nd|rd|th))\s+schedule\b|\bschedule\s+(\d{1,2}|[ivx]{1,4})\b", re.I
)
_LIST_NAMED = re.compile(r"\b(union|state|concurrent)\s+list\b", re.I)
_LIST_NUM = re.compile(r"\blist\s+(iii|ii|i|1|2|3)\b", re.I)
_ENTRY = re.compile(r"\bentry\s+(\d{1,3}[A-Za-z]?)\b", re.I)
_PARA = re.compile(r"\bpara(?:graph)?\.?\s+(\d{1,2}[A-Za-z]{0,2})\b|\bform\s+([ivx]{1,4}[ab]?)\b", re.I)
_PART = re.compile(r"\bpart\s+([ivxl]{1,5}[a-c]?|\d{1,2}[a-c]?)\b(?!\s+of\s+the\s+\w+\s+schedule)", re.I)
_AMEND_NUM = re.compile(r"\b(\d{1,3})(?:st|nd|rd|th)?\s+(?:constitution(?:al)?\s+)?amendment\b", re.I)
_AMEND_WORDS = re.compile(
    r"\b((?:one[\s-]+)?hundred(?:th)?(?:\s+and)?(?:\s+[a-z]+(?:-[a-z]+)?)?|[a-z]+(?:-[a-z]+)?)\s+amendment\b", re.I
)
_PREAMBLE = re.compile(r"\bpreamble\b", re.I)
_LIST_ROMAN = {
    "union": "I",
    "state": "II",
    "concurrent": "III",
    "i": "I",
    "ii": "II",
    "iii": "III",
    "1": "I",
    "2": "II",
    "3": "III",
}


@dataclass
class Mention:
    """A reference found in text, before checking it exists."""

    kind: str  # article | schedule | part | amendment | preamble
    raw: str
    number: str = ""
    path: list[str] = field(default_factory=list)
    list_: str = ""
    entry: str = ""
    para: str = ""


@dataclass
class Reference:
    """A mention resolved against the corpus."""

    mention: Mention
    id: str | None
    exists: bool
    partial: bool = False
    note: str = ""
    related: list[str] = field(default_factory=list)


def _article_number(num: str, a: str | None, b: str | None) -> str:
    """Normalise "21", "21-A", "21a" to "21A"."""
    return num + (a or b or "").upper()


def _path(raw: str) -> list[str]:
    """Split "(1)(a)" into ["1", "a"]."""
    return [p.strip() for p in re.findall(r"\(\s?([0-9A-Za-z]{1,4})\s?\)", raw or "")]


def parse(text: str) -> list[Mention]:
    """Find every explicit reference in text, in order of appearance."""
    found: list[tuple[int, Mention]] = []
    taken: list[tuple[int, int]] = []

    for m in _CLAUSE_OF.finditer(text):
        inner, outer = m.group(2), m.group(3)
        path = [outer, inner] if outer else [inner]
        number = _article_number(m.group(4), m.group(5), m.group(6))
        found.append((m.start(), Mention("article", m.group(0), number, path)))
        taken.append(m.span())

    for regex in (_ARTICLE, _HINDI_ARTICLE):
        for m in regex.finditer(text):
            if any(s <= m.start() < e for s, e in taken):
                continue
            first = _article_number(m.group(1), m.group(2), m.group(3))
            found.append((m.start(), Mention("article", m.group(0), first, _path(m.group(4)))))
            tail = m.group(5) if regex is _ARTICLE else ""
            prev = int(m.group(1))
            for more in _MORE.finditer(tail or ""):
                num = _article_number(more.group(2), more.group(3), more.group(4))
                if more.group(1).lower() == "to" and num.isdigit() and 0 < int(num) - prev <= 30:
                    for n in range(prev + 1, int(num) + 1):
                        found.append((m.start(), Mention("article", more.group(0), str(n))))
                else:
                    found.append((m.start(), Mention("article", more.group(0), num, _path(more.group(5)))))
                if num.isdigit():
                    prev = int(num)

    sched = _SCHEDULE.search(text)
    list_m = _LIST_NAMED.search(text) or _LIST_NUM.search(text)
    entry = _ENTRY.search(text)
    para = _PARA.search(text)
    if sched or list_m:
        if sched:
            word = (sched.group(1) or sched.group(2)).lower()
            if word in _ORD_WORDS:
                n = _ORD_WORDS.index(word) + 1
            elif word in _ROMAN:
                n = _ROMAN[word]
            else:
                n = int(re.sub(r"\D", "", word))
        else:
            n = 7  # Lists only exist in the Seventh Schedule.
        mention = Mention("schedule", (sched or list_m).group(0), str(n))
        if list_m:
            mention.list_ = _LIST_ROMAN[list_m.group(1).lower()]
        if entry:
            mention.entry = entry.group(1).upper()
        if para:
            mention.para = (para.group(1) or para.group(2)).upper()
        found.append(((sched or list_m).start(), mention))

    for m in _PART.finditer(text):
        token = m.group(1).lower()
        suffix = token[-1].upper() if token[-1] in "abc" and token[:-1] else ""
        core = token[:-1] if suffix else token
        roman = _TO_ROMAN.get(int(core)) if core.isdigit() else core.upper()
        if roman and not (sched and sched.start() < m.start() < sched.end() + 40):
            found.append((m.start(), Mention("part", m.group(0), roman + suffix)))

    for m in _AMEND_NUM.finditer(text):
        found.append((m.start(), Mention("amendment", m.group(0), str(int(m.group(1))))))
    for m in _AMEND_WORDS.finditer(text):
        n = ordinal_to_int(m.group(1))
        if n and not any(x.kind == "amendment" and x.number == str(n) for _, x in found):
            found.append((m.start(), Mention("amendment", m.group(0), str(n))))

    if _PREAMBLE.search(text):
        found.append((_PREAMBLE.search(text).start(), Mention("preamble", "preamble")))

    found.sort(key=lambda x: x[0])
    out, seen = [], set()
    for _, mention in found:
        key = (mention.kind, mention.number, tuple(mention.path), mention.list_, mention.entry, mention.para)
        if key not in seen:
            seen.add(key)
            out.append(mention)
    return out


class Resolver:
    """Resolves mentions to provision ids in a corpus database."""

    def __init__(self, con: sqlite3.Connection) -> None:
        """Load the id set and per-Schedule paragraph/entry lookups."""
        self.con = con
        rows = con.execute("SELECT id, kind, number, parent_id, schedule FROM provisions").fetchall()
        self.ids = {r[0] for r in rows}
        self.articles = sorted(
            (r[2] for r in rows if r[1] == "article"), key=lambda n: (int(re.match(r"\d+", n).group()), n)
        )
        self.sched_units: dict[tuple[str, str, str], list[str]] = {}
        for r in rows:
            if r[1] in ("entry", "paragraph", "form"):
                self.sched_units.setdefault((r[4], r[1], r[2]), []).append(r[0])
        self.parent = {r[0]: r[3] for r in rows}

    def _neighbours(self, number: str) -> list[str]:
        """Return existing Article numbers closest to a missing one."""
        base = int(re.match(r"\d+", number).group())
        near = [a for a in self.articles if abs(int(re.match(r"\d+", a).group()) - base) <= 1]
        if not near:  # e.g. "Article 400": point to the closest real number (the last Article)
            near = sorted(self.articles, key=lambda a: abs(int(re.match(r"\d+", a).group()) - base))[:1]
        return [f"art:{a}" for a in near[:6]]

    def resolve(self, mention: Mention) -> Reference:
        """Resolve one mention."""
        if mention.kind == "preamble":
            return Reference(mention, "preamble", True)
        if mention.kind == "part":
            pid = f"part:{mention.number}"
            return Reference(
                mention,
                pid if pid in self.ids else None,
                pid in self.ids,
                note="" if pid in self.ids else "no such Part",
            )
        if mention.kind == "amendment":
            touched = [
                r[0]
                for r in self.con.execute(
                    """SELECT DISTINCT pe.provision_id FROM provision_events pe JOIN events e ON e.id = pe.event_id
                       JOIN provisions p ON p.id = pe.provision_id WHERE e.amendment_no = ? ORDER BY p.ord""",
                    (int(mention.number),),
                )
            ]
            note = "" if touched else "no footnote in this edition cites this amendment"
            return Reference(mention, f"amend:{mention.number}", bool(touched), note=note, related=touched)
        if mention.kind == "schedule":
            return self._schedule(mention)
        return self._article(mention)

    def _article(self, mention: Mention) -> Reference:
        """Resolve an Article reference with an optional clause path."""
        base = f"art:{mention.number}"
        if base not in self.ids:
            last = self.articles[-1]
            note = f"Article {mention.number} does not exist"
            if int(re.match(r"\d+", mention.number).group()) > int(re.match(r"\d+", last).group()):
                note += f"; the Articles are numbered 1 to {last}, with lettered insertions such as 21A"
            return Reference(
                mention,
                None,
                False,
                note=note,
                related=self._neighbours(mention.number),
            )
        current = base
        for label in mention.path:
            options = (
                [f"{current}:cl:{label.upper()}"]
                if label[0].isdigit()
                else [f"{current}:sub:{label.lower()}", f"{current}:item:{label.lower()}"]
            )
            nxt = next((o for o in options if o in self.ids), None)
            if nxt is None:
                return Reference(mention, current, True, partial=True, note=f"no ({label}) under {current}")
            current = nxt
        return Reference(mention, current, True)

    def _schedule(self, mention: Mention) -> Reference:
        """Resolve a Schedule reference with optional List, entry or paragraph."""
        sid = f"sch:{mention.number}"
        if sid not in self.ids:
            return Reference(mention, None, False, note=f"there is no Schedule {mention.number}")
        container = f"{sid}:list:{mention.list_}" if mention.list_ else sid
        if container not in self.ids:
            return Reference(mention, sid, True, partial=True, note=f"no List {mention.list_} in this Schedule")
        if mention.entry:
            for pid in self.sched_units.get((mention.number, "entry", mention.entry), []):
                if pid.startswith(container + ":") or container == sid:
                    return Reference(mention, pid, True)
            return Reference(mention, container, True, partial=True, note=f"no entry {mention.entry}")
        if mention.para:
            for kind in ("paragraph", "form"):
                hits = self.sched_units.get((mention.number, kind, mention.para), [])
                if hits:
                    return Reference(mention, hits[0], True)
            return Reference(mention, sid, True, partial=True, note=f"no paragraph {mention.para}")
        return Reference(mention, container, True)

    def resolve_all(self, text: str) -> list[Reference]:
        """Parse and resolve every reference in text."""
        return [self.resolve(m) for m in parse(text)]
