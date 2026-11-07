"""Parse classified PDF lines into the Constitution's provision tree.

The tree mirrors how the Constitution is cited: Preamble; Parts and Chapters;
Articles with clauses "(1)", sub-clauses "(a)", items "(i)", provisos and
Explanations; Schedules with their Parts/Lists, paragraphs and entries; and the
reference Appendices.

Footnote markers stay inline in each provision's text, rewritten from page-local
``{^n}`` to edition-global ``{^page.n}`` ids so a provision that spans pages still
links to the right footnotes.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field

from constitution_rag.ingest.extract import Line, Page

ORDINALS = [
    "FIRST",
    "SECOND",
    "THIRD",
    "FOURTH",
    "FIFTH",
    "SIXTH",
    "SEVENTH",
    "EIGHTH",
    "NINTH",
    "TENTH",
    "ELEVENTH",
    "TWELFTH",
]
# Schedules whose paragraphs have bold headings; their other numbered lines (e.g.
# the table rows in the Sixth Schedule's paragraph 20) are not new paragraphs.
HEADED_SCHEDULES = {5, 6, 10}
# Schedules whose numbered units are list entries rather than headed paragraphs.
ENTRY_SCHEDULES = {1, 4, 7, 8, 9, 11, 12}

_LEAD = re.compile(r"^(?:\{\^[^}]+\}|\[|\*|\s)+")
_MARKER = re.compile(r"\{\^([^}]+)\}")
_PART = re.compile(r"^PART ([IVXL]+[A-C]?)$")
_CHAPTER = re.compile(r"^CHAPTER ([IVXL]+)\.?\s*[—–-]\s*(.*)$")
_SCHEDULE = re.compile(r"^(" + "|".join(ORDINALS) + r") SCHEDULE\b\s*[—–-]?\s*(.*)$")
_APPENDIX = re.compile(r"^APPENDIX ([IVX]+)\.?\s*[—–-]?\s*(.*)$")
_SCHED_PART = re.compile(r"^PART ([A-Z])$")
_SCHED_ROMAN_PART = re.compile(r"^([IVX]+)\.\s+(THE [A-Z ]+)$")
_LIST = re.compile(r"^List ([IVX]+)\s*[—–-]\s*(.*)$")
# "371-I." and "243Z-I." are printed with a hyphen; numbers are normalised without it.
_NUMBERED = re.compile(r"^(\d{1,3}(?:[A-Z]{0,2}-?[A-Z])?)(?:\.\]?|\*)")
_ARTICLE_REFS = re.compile(r"^\(?Articles? \d")
_BOLD_NUMBER = re.compile(r"^\d{1,3}(?:[A-Z]{0,2}-?[A-Z])?\b")
_CLAUSE = re.compile(r"^\((\d{1,2}[A-Z]{0,2})\)")
_SUBCLAUSE = re.compile(r"^\(([a-z]{1,3})\)")
_CLAUSE_THEN_SUB = re.compile(r"^((?:\{\^[^}]+\}|\[)*\(\d{1,2}[A-Z]{0,2}\)\s*)((?:\{\^[^}]+\}|\[)*\((a)\).*)$")
_PROVISO = re.compile(r"^Provided\b")
_EXPLANATION = re.compile(r"^Explanation\b")
_DASH = re.compile(r"\.?\]?\.?\s*[—–]|\.-(?=\s|$)")
_ROMAN = re.compile(r"^(?=[ivxl]+$)l?x{0,3}(ix|iv|v?i{0,3})$")
_TERMINAL = re.compile(r"([;:.,—–\]*]|\bor|\band)\s*$")


@dataclass
class Provision:
    """One node of the provision tree."""

    id: str
    kind: str
    number: str = ""
    heading: str = ""
    text: str = ""
    parent_id: str | None = None
    children: list[str] = field(default_factory=list)
    order: int = 0
    part: str = ""
    chapter: str = ""
    group: str = ""
    schedule: str = ""
    page_start: int = 0
    page_end: int = 0
    status: str = "in_force"

    def markers(self) -> list[str]:
        """Return the global footnote/note ids referenced in this node's own text."""
        return _MARKER.findall(self.text) + _MARKER.findall(self.heading)


def lead_stripped(text: str) -> str:
    """Return text without leading markers, brackets and spaces (for pattern tests)."""
    return _LEAD.sub("", text)


def plain(text: str) -> str:
    """Remove marker tokens from text."""
    return _MARKER.sub("", text)


def _globalise(line: Line) -> str:
    """Rewrite page-local marker tokens to edition-global ``{^page.n}`` ids."""
    return _MARKER.sub(lambda m: "{^" + f"{line.page}.{m.group(1)}" + "}", line.text)


def _join(a: str, b: str) -> str:
    """Join wrapped lines, undoing end-of-line hyphenation of lower-case words."""
    if not a:
        return b
    if a.endswith("-") and b[:1].islower() and not a.endswith(" -"):
        return a[:-1] + b
    return f"{a} {b}"


class Parser:
    """Stateful walker that builds the provision tree from body lines."""

    def __init__(self, margins: dict[int, float] | None = None) -> None:
        """Initialise empty tree state; margins maps page index to its left margin."""
        self.margins = margins or {}
        self.indent: dict[str, float] = {}
        self.line_indent = 0.0
        self.nodes: dict[str, Provision] = {}
        self.order = 0
        self.part = ""
        self.part_id: str | None = None
        self.chapter = ""
        self.chapter_id: str | None = None
        self.group = ""
        self.schedule: int | None = None
        self.schedule_id: str | None = None
        self.sched_container: str | None = None
        self.region = "front"
        self.unit: Provision | None = None
        self.stack: list[tuple[float, Provision]] = []
        self.current: Provision | None = None
        self.pending_title: Provision | None = None
        self.title_lines = 0
        self.heading_first = False
        self.form_base = ""
        # Markers on lines that are not stored themselves (group headings, omitted
        # sub-headings); they are attached to the next provision opened.
        self.orphans: list[str] = []
        self.heading_open = False

    # -- node helpers -------------------------------------------------------

    def add(self, node: Provision, parent: Provision | None, page: int) -> Provision:
        """Register a node under parent, de-duplicating its id if needed."""
        base, k = node.id, 2
        while node.id in self.nodes:
            node.id = f"{base}~{k}"
            k += 1
        self.order += 1
        node.order = self.order
        node.page_start = node.page_end = page
        node.part, node.chapter, node.group = self.part, self.chapter, self.group
        node.schedule = str(self.schedule or "")
        if parent is not None:
            node.parent_id = parent.id
            parent.children.append(node.id)
        if self.orphans and node.kind in ("article", "paragraph", "entry", "form"):
            node.heading = "".join(re.findall(r"\{\^[^}]+\}", "".join(self.orphans))) + node.heading
            self.orphans = []
        self.nodes[node.id] = node
        self.indent[node.id] = self.line_indent
        return node

    def append_text(self, node: Provision, text: str, page: int) -> None:
        """Append a wrapped line to a node's own text."""
        node.text = _join(node.text, text)
        node.page_end = page

    # -- structural transitions --------------------------------------------

    def close_unit(self) -> None:
        """Finish the current article/paragraph/entry."""
        self.title_lines = 0
        self.unit = None
        self.stack = []
        self.current = None
        self.heading_open = False

    def open_part(self, number: str, page: int) -> None:
        """Start a new Part of the Constitution."""
        self.close_unit()
        self.region = "articles"
        self.part, self.chapter, self.group = number, "", ""
        self.chapter_id = None
        node = self.add(Provision(id=f"part:{number}", kind="part", number=number), None, page)
        self.part_id = node.id
        self.pending_title = node

    def open_chapter(self, number: str, title: str, page: int) -> None:
        """Start a Chapter inside the current Part."""
        self.close_unit()
        self.chapter, self.group = number, ""
        parent = self.nodes.get(self.part_id) if self.part_id else None
        node = self.add(
            Provision(id=f"{self.part_id}:ch:{number}", kind="chapter", number=number, heading=title), parent, page
        )
        self.chapter_id = node.id
        self.pending_title = node

    def open_schedule(self, ordinal: str, title: str, page: int) -> None:
        """Start one of the twelve Schedules."""
        self.close_unit()
        self.region = "schedules"
        self.schedule = ORDINALS.index(ordinal) + 1
        self.part = self.chapter = self.group = ""
        node = self.add(
            Provision(id=f"sch:{self.schedule}", kind="schedule", number=str(self.schedule), heading=title), None, page
        )
        self.schedule_id = node.id
        self.sched_container = node.id
        self.pending_title = node if not title else None

    def open_sched_part(self, kind: str, number: str, title: str, page: int) -> None:
        """Start a Part or List inside a Schedule."""
        self.close_unit()
        parent = self.nodes[self.schedule_id]
        node = self.add(
            Provision(id=f"{self.schedule_id}:{kind}:{number}", kind=f"schedule_{kind}", number=number, heading=title),
            parent,
            page,
        )
        self.sched_container = node.id
        self.pending_title = node if not title else None

    def open_appendix(self, number: str, title: str, page: int) -> None:
        """Start a reference Appendix (not part of the constitutional text)."""
        self.close_unit()
        self.region = "appendices"
        self.schedule = None
        self.part = self.chapter = self.group = ""
        node = self.add(Provision(id=f"app:{number}", kind="appendix", number=number, heading=title), None, page)
        self.unit = node
        self.current = node
        self.stack = [(0, node)]

    def open_article(self, number: str, page: int) -> Provision:
        """Start an Article (or a headed Schedule paragraph) with a bold heading."""
        self.close_unit()
        if self.region == "schedules":
            container = self.nodes[self.sched_container]
            node = Provision(id=f"{container.id}:para:{number}", kind="paragraph", number=number)
            parent = container
        else:
            parent = self.nodes.get(self.chapter_id or self.part_id or "")
            node = Provision(id=f"art:{number}", kind="article", number=number)
        node = self.add(node, parent, page)
        self.unit = node
        self.current = node
        self.stack = [(0, node)]
        self.heading_open = True
        self.heading_first = True
        return node

    def open_entry(self, number: str, page: int, kind: str | None = None) -> Provision:
        """Start an un-headed numbered entry, paragraph or form inside a Schedule."""
        self.close_unit()
        container = self.nodes[self.sched_container]
        kind = kind or ("entry" if self.schedule in ENTRY_SCHEDULES else "paragraph")
        short = {"entry": "entry", "paragraph": "para", "form": "form"}[kind]
        node = self.add(Provision(id=f"{container.id}:{short}:{number}", kind=kind, number=number), container, page)
        self.unit = node
        self.current = node
        self.stack = [(0, node)]
        return node

    def open_child(self, kind: str, label: str, level: float, page: int) -> Provision:
        """Open a clause/sub-clause/item/proviso/explanation at the given depth."""
        while len(self.stack) > 1 and self.stack[-1][0] >= level:
            self.stack.pop()
        parent = self.stack[-1][1]
        if kind in ("proviso", "explanation"):
            count = sum(1 for c in parent.children if self.nodes[c].kind == kind) + 1
            label = label or str(count)
        short = {"clause": "cl", "subclause": "sub", "item": "item", "proviso": "prov", "explanation": "expl"}[kind]
        node = self.add(Provision(id=f"{parent.id}:{short}:{label}", kind=kind, number=label), parent, page)
        self.stack.append((level, node))
        self.current = node
        return node

    # -- line classification -------------------------------------------------

    def attach_level(self) -> float:
        """Return the level for a proviso/Explanation starting on the current line.

        It belongs to the deepest open node whose first line is not indented more
        than the proviso itself: a proviso indented like sub-clause (a) qualifies
        (a); one indented like the clause qualifies the whole clause.
        """
        for level, node in reversed(self.stack):
            if node.kind in ("proviso", "explanation"):
                continue
            if self.indent.get(node.id, 0.0) <= self.line_indent + 3:
                return level + 0.5
        return 0.5

    def classify_paren(self, label: str) -> tuple[str, float]:
        """Decide whether "(x)" is a sub-clause letter or a roman-numeral item."""
        letters = [n for lv, n in self.stack if n.kind == "subclause"]
        items = [n for lv, n in self.stack if n.kind == "item"]
        if _ROMAN.match(label):
            if items and _roman_next(items[-1].number) == label:
                return "item", 3
            if letters and _letter_next(letters[-1].number) == label:
                return "subclause", 2
            if label in ("i", "ii", "iii", "iv", "vi", "vii", "viii", "ix", "xi", "xii", "xiii", "xiv"):
                return "item", 3
            if not letters and label in ("v", "x", "l"):
                return "item", 3
        return "subclause", 2

    def feed(self, line: Line, nxt: Line | None, prev: Line | None) -> None:
        """Consume one body line."""
        text = _globalise(line)
        t0 = lead_stripped(plain(line.text)).strip()
        page = line.page
        self.line_indent = line.x0 - self.margins.get(page, 79.7)
        nxt_is_heading = (
            nxt is not None and nxt.bold_chars > 2 and bool(_NUMBERED.match(lead_stripped(plain(nxt.text))))
        )
        if not t0:
            # A bare "{^2}* * * *" line marks omitted text. Before a heading it belongs
            # to what follows (e.g. an omitted sub-heading); otherwise to the current text.
            if "{^" in text:
                if self.current is not None and not nxt_is_heading:
                    self.append_text(self.current, text, page)
                else:
                    self.orphans.append(text)
            return

        if t0 == "PREAMBLE":
            self.close_unit()
            self.region = "preamble"
            node = self.add(Provision(id="preamble", kind="preamble", heading="Preamble"), None, page)
            self.unit = self.current = node
            self.stack = [(0, node)]
            return

        if m := _APPENDIX.match(t0):
            self.open_appendix(m.group(1), m.group(2).strip(" .—"), page)
            return
        if m := _SCHEDULE.match(t0):
            self.open_schedule(m.group(1), m.group(2).strip(" .—"), page)
            self._keep_lead_markers(text, self.nodes[self.schedule_id])
            return
        if self.region in ("preamble", "articles", "front") and (m := _PART.match(t0)):
            self.open_part(m.group(1), page)
            self._keep_lead_markers(text)
            return
        if self.region == "articles" and (m := _CHAPTER.match(t0)):
            self.open_chapter(m.group(1), m.group(2).strip(), page)
            self._keep_lead_markers(text)
            return
        if self.region == "schedules":
            # The Sixth Schedule's "PART I/II" are rows of the table in paragraph 20.
            if self.schedule != 6 and (m := _SCHED_PART.match(t0)):
                self.open_sched_part("part", m.group(1), "", page)
                return
            if m := _SCHED_ROMAN_PART.match(t0):
                self.open_sched_part("part", m.group(1), m.group(2).title(), page)
                return
            if m := _LIST.match(t0):
                self.open_sched_part("list", m.group(1), m.group(2).strip(" .—"), page)
                return

        # Third Schedule oath forms are numbered "I", "II", "[III", with sub-forms "A", "B".
        if self.schedule == 3 and line.x0 > 200 and (m := re.match(r"^([IVX]+|[AB])$", t0.strip("[]"))):
            label = m.group(1)
            if label in ("A", "B"):
                label = self.form_base + label
            else:
                self.form_base = label
            self.pending_title = None
            node = self.open_entry(label, page, kind="form")
            node.heading = "".join(re.findall(r"\{\^[^}]+\}", text)) + node.heading
            return

        # Titles that follow a Part/Chapter/Schedule heading line, e.g. "FUNDAMENTAL RIGHTS",
        # and a Schedule's "[Articles 1 and 4]" line. Titles are centred or bold.
        if self.pending_title is not None and not _NUMBERED.match(t0):
            if _ARTICLE_REFS.match(t0):
                self.pending_title.text = _join(self.pending_title.text, text.strip())
                return
            letters = [c for c in t0 if c.isalpha()]
            upper = bool(letters) and all(c.isupper() for c in letters)
            mostly_bold = line.bold_chars > 0.5 * len(t0.replace(" ", ""))
            first_title = self.pending_title.kind in ("schedule", "part") and line.x0 > 150 and not self.title_lines
            if (upper or mostly_bold or first_title) and len(t0) < 90 and self.title_lines < 4:
                self.pending_title.heading = _join(self.pending_title.heading, text.strip())
                self.title_lines += 1
                return
            # A Title-case centred line after a Part/Chapter title is a group heading.
            self.pending_title = None

        if self.region == "front":
            return

        # Group sub-headings between Articles ("Right to Equality").
        if (
            self.region == "articles"
            and line.x0 > 170
            and len(t0) < 70
            and not _TERMINAL.search(t0.rstrip("]"))
            and nxt is not None
            and (nxt.bold_chars > 2 or nxt.x0 > 170)
            and _NUMBERED.match(lead_stripped(plain(nxt.text)))
        ):
            self.close_unit()
            self.group = t0.strip("[]")
            self.orphans += re.findall(r"\{\^[^}]+\}", text)
            return

        # Bold numbered heading: an Article, or a headed Schedule paragraph.
        m = _NUMBERED.match(t0)
        bold_number = bool(_BOLD_NUMBER.match(lead_stripped(plain(line.bold_prefix))))
        # Schedule paragraph headings are bold but their numbers sometimes are not.
        if m and line.bold_chars >= 2 and (bold_number or (self.region == "schedules" and line.bold_chars >= 4)):
            if self.region in ("articles", "schedules"):
                node = self.open_article(m.group(1).replace("-", ""), page)
                self._heading_line(node, text, page)
                self.pending_title = None
                return
        if self.unit is not None and self.heading_open:
            self._heading_line(self.unit, text, page)
            return

        # Un-headed numbered entries/paragraphs inside Schedules ("1. Public order ...").
        # Table rows end in numbers rather than punctuation, so an indented first line
        # also counts as a start.
        if (
            self.region == "schedules"
            and m
            and self.sched_container
            and self.schedule not in HEADED_SCHEDULES
            and (self._starts_block(line, prev) or self.line_indent > 15)
        ):
            self.pending_title = None
            node = self.open_entry(m.group(1).replace("-", ""), page)
            self.append_text(node, text, page)
            return

        if self.unit is None:
            if self.region == "schedules" and self.sched_container:
                container = self.nodes[self.sched_container]
                self.append_text(container, text, page)
            return

        self.pending_title = None
        if self.region != "appendices" and self._starts_block(line, prev):
            if m := _CLAUSE.match(t0):
                self.open_clause(m.group(1), text, page)
                return
            if m := _SUBCLAUSE.match(t0):
                kind, level = self.classify_paren(m.group(1))
                node = self.open_child(kind, m.group(1), level, page)
                self.append_text(node, text, page)
                return
            if _PROVISO.match(t0):
                node = self.open_child("proviso", "", self.attach_level(), page)
                self.append_text(node, text, page)
                return
            if _EXPLANATION.match(t0):
                node = self.open_child("explanation", "", self.attach_level(), page)
                self.append_text(node, text, page)
                return
        self.append_text(self.current, text, page)

    def _keep_lead_markers(self, text: str, node: Provision | None = None) -> None:
        """Carry markers printed on a Part/Chapter/Schedule heading line into its heading."""
        node = node or self.pending_title
        markers = "".join(re.findall(r"\{\^[^}]+\}", text))
        if node is not None and markers:
            node.heading = markers + node.heading

    def _starts_block(self, line: Line, prev: Line | None) -> bool:
        """Decide whether a pattern-matching line really starts a new block.

        A wrapped line can begin with "(a)" ("... under sub-clause / (a) of clause
        (7)"), so the previous line must end a sentence or list item, or the line
        must be indented further than its predecessor.
        """
        if prev is None:
            return True
        prev_text = plain(prev.text).rstrip()
        # A centred previous line is a title ("Languages"), so this line starts a block.
        return bool(_TERMINAL.search(prev_text)) or line.x0 > prev.x0 + 8 or prev.x0 > line.x0 + 40

    def _heading_line(self, node: Provision, text: str, page: int) -> None:
        """Accumulate a bold heading until its closing dash, then start the body."""
        body = plain(text)
        raw = text
        if self.heading_first:
            self.heading_first = False
            # Drop the leading number ("21A." / "[21A.") but keep any markers.
            raw = re.sub(r"^((?:\{\^[^}]+\}|\[|\*|\s)*)\d{1,3}(?:[A-Z]{0,2}-?[A-Z])?\.\]?\s*", r"\1", raw)
        dash = _DASH.search(plain(raw)) if body else None
        if dash is None:
            node.heading = _join(node.heading, raw.strip())
            node.page_end = page
            return
        # Split the marker-bearing text at the same dash.
        idx = _find_dash(raw)
        head, rest = raw[:idx], raw[idx:]
        rest = re.sub(r"^(?:\.?\]?\.?\s*[—–]|\.-)\s*", "", rest)
        node.heading = _join(node.heading, head.strip()).strip()
        self.heading_open = False
        if re.match(r"^\]?\s*Omitted\b", plain(rest).strip()) or plain(node.heading).startswith("["):
            if "Omitted" in plain(rest) or "omitted" in plain(rest):
                node.status = "omitted"
        if not rest.strip():
            return
        t0 = lead_stripped(plain(rest))
        if m := _CLAUSE.match(t0):
            self.open_clause(m.group(1), rest, page)
        else:
            self.append_text(node, rest, page)

    def open_clause(self, label: str, text: str, page: int) -> None:
        """Open clause (n); if the line continues straight into "(a)", open that too.

        Some clauses are printed as "(2)(a) There shall be ..." or "[(7) (a)]".
        """
        clause = self.open_child("clause", label, 1, page)
        m = _CLAUSE_THEN_SUB.match(text)
        if not m:
            self.append_text(clause, text, page)
            return
        self.append_text(clause, m.group(1).strip(), page)
        sub = self.open_child("subclause", m.group(3), 2, page)
        self.append_text(sub, m.group(2), page)


def _find_dash(text: str) -> int:
    """Return the index where the heading/body separator dash sequence starts."""
    m = _DASH.search(text)
    return m.start() if m else len(text)


def _roman_next(r: str) -> str:
    """Return the roman numeral after r (lower case)."""
    values = ["i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x", "xi", "xii", "xiii", "xiv", "xv"]
    values += ["xvi", "xvii", "xviii", "xix", "xx", "xxi", "xxii", "xxiii", "xxiv", "xxv"]
    return values[values.index(r) + 1] if r in values[:-1] else ""


def _letter_next(label: str) -> str:
    """Return the label after a sub-clause letter label ("h" -> "i", "aa" -> "ab")."""
    if len(label) == 1:
        return chr(ord(label) + 1)
    return label[:-1] + chr(ord(label[-1]) + 1)


def body_lines(pages: Iterable[Page], first_page: int) -> Iterator[Line]:
    """Yield body lines from first_page onward in reading order."""
    for page in pages:
        if page.index >= first_page:
            yield from page.body


def parse(pages: list[Page], first_page: int = 31) -> dict[str, Provision]:
    """Parse pages into an ordered dict of provisions keyed by id."""
    margins = {p.index: min((ln.x0 for ln in p.body), default=79.7) for p in pages}
    parser = Parser(margins)
    lines = list(body_lines(pages, first_page))
    for i, line in enumerate(lines):
        nxt = lines[i + 1] if i + 1 < len(lines) else None
        prev = lines[i - 1] if i > 0 else None
        parser.feed(line, nxt, prev)
    return parser.nodes
