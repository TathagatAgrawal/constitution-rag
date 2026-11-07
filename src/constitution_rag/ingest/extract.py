"""Character-level extraction of the official PDF into classified lines.

Plain text extraction loses the superscript footnote markers (e.g. the "2" in
"2[21A. Right to education"), so this module works from pdfplumber's per-character
font size and name. Sizes are always judged relatively (markers against their own
line, small notes against the page body), because the edition mixes 15.5pt, 14pt,
12.5pt and 11pt body pages.

Markers are encoded inline as ``{^n}`` (numbered footnote) or ``{^*}`` (symbol
note marker) so later stages can link text to footnotes and strip them for display.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import pdfplumber

HEADER_BOTTOM = 100.0
FOOTER_TOP = 720.0
MARKER_RATIO = 0.75

# "1. Ins.", but the edition also prints "1.Ins." and "1 Subs.".
_FOOTNOTE_START = re.compile(r"^(\d{1,2})(?:\.\s*(?=\S)|\s+(?=[A-Z“\"*(]))")
# Leftover text of a superseded footnote ("date yet to be notified") that the
# edition overprints next to its correction on the 106th Amendment pages.
_OVERLAY_ARTEFACT = re.compile(r"^\(?(date yet to be|notified\)\.?|\(date yet to be notified\)\.?)$")
_HEADER_TEXT = re.compile(r"^(?:\(?[0-9ivxlc]+\)?\s+.*CONSTITUTION OF INDIA.*|.*Contents|\(.*\))$")
_FOOTER_TEXT = re.compile(r"^\(?[0-9ivxlc]+\)?$")
_MARKER_TOKEN = re.compile(r"\{\^(\d+|\*+)\}")


@dataclass
class Line:
    """One visual line of text on a page, with inline marker tokens."""

    page: int
    top: float
    x0: float
    text: str
    size: float
    bold_chars: int
    bold_prefix: str


@dataclass
class Footnote:
    """A numbered footnote at the bottom of a page."""

    page: int
    number: int
    text: str


@dataclass
class Note:
    """An un-numbered small-type note, e.g. a substitution 'yet to be notified'.

    ``symbol`` is the run of asterisks that introduces it ("*", "**"), or "" when
    the note has no symbol.
    """

    page: int
    text: str
    symbol: str = ""


@dataclass
class Page:
    """The classified contents of one PDF page."""

    index: int
    body_size: float
    header: list[Line] = field(default_factory=list)
    body: list[Line] = field(default_factory=list)
    footnotes: list[Footnote] = field(default_factory=list)
    notes: list[Note] = field(default_factory=list)
    footer: list[Line] = field(default_factory=list)
    artefacts: list[Line] = field(default_factory=list)


def strip_markers(text: str) -> str:
    """Remove ``{^n}`` marker tokens from text."""
    return _MARKER_TOKEN.sub("", text)


def _line_text(line: dict, marker_max: float) -> tuple[str, int, str]:
    """Rebuild a line's text with marker tokens, and count/collect leading bold text.

    pdfplumber's line text contains inferred spaces that are not in the char list,
    so the text and chars are walked together to keep them aligned.
    """
    chars = [c for c in line["chars"]]
    out: list[str] = []
    j = 0
    pending_marker: list[str] = []
    bold = 0
    bold_prefix: list[str] = []
    prefix_open = True

    def flush() -> None:
        """Emit any collected marker characters as one token."""
        if pending_marker:
            token = "".join(pending_marker)
            m = re.match(r"(\d+)(.*)", token)
            if m:
                # "2***" (marker followed by omission asterisks) -> {^2}***
                out.append("{^" + m.group(1) + "}" + m.group(2))
            else:
                # Symbol markers keep their star count: "**" refers to the "**" note.
                out.append("{^" + "*" * max(1, token.count("*") + token.count("\uf02a")) + "}")
            pending_marker.clear()

    for ch in line["text"]:
        if j < len(chars) and chars[j]["text"] == ch:
            # The edition uses a private-use glyph for its note asterisks.
            ch = "*" if ch == "\uf02a" else ch
            c = chars[j]
            j += 1
            is_bold = "Bold" in c["fontname"]
            if is_bold and ch.strip():
                bold += 1
            if c["size"] <= marker_max and ch.strip() and (ch.isdigit() or not ch.isalnum()) and ch not in "[]().,":
                pending_marker.append(ch)
                continue
            flush()
            out.append(ch)
            if prefix_open:
                if is_bold or not ch.strip():
                    bold_prefix.append(ch)
                elif bold_prefix and any(x.strip() for x in bold_prefix):
                    prefix_open = False
        else:
            # Inferred space (or ligature mismatch): keep the text as-is.
            flush()
            out.append(ch)
    flush()
    return "".join(out), bold, "".join(bold_prefix).strip()


def _dominant_size(line: dict) -> float:
    """Most common rounded font size among visible characters of a line."""
    sizes = Counter(round(c["size"], 1) for c in line["chars"] if c["text"].strip())
    return sizes.most_common(1)[0][0] if sizes else 0.0


def extract_page(page: pdfplumber.page.Page, index: int) -> Page:
    """Classify one page's lines into header, body, footnotes, notes and footer."""
    raw = page.extract_text_lines(return_chars=True)
    weights: Counter[float] = Counter()
    for ln in raw:
        if HEADER_BOTTOM < ln["top"] < FOOTER_TOP:
            for c in ln["chars"]:
                if c["text"].strip():
                    weights[round(c["size"], 1)] += 1
    # The body is the largest size covering a fifth of the page: notes or footnotes
    # can outnumber the body text on a page, so the plain mode is not enough.
    total = sum(weights.values())
    common = [size for size, n in weights.items() if size >= 10.5 and n >= 0.2 * total]
    body_size = max(common) if common else (weights.most_common(1)[0][0] if weights else 14.0)

    result = Page(index=index, body_size=body_size)
    lines: list[Line] = []
    for ln in raw:
        size = _dominant_size(ln)
        # Judge markers against the larger of the line's and the page's body size:
        # small-caps headings have a small dominant size, and some pages have more
        # footnote text than body text.
        text, bold, bold_prefix = _line_text(ln, max(size, body_size) * MARKER_RATIO)
        lines.append(
            Line(
                page=index,
                top=ln["top"],
                x0=ln["x0"],
                text=text.strip(),
                size=size,
                bold_chars=bold,
                bold_prefix=bold_prefix,
            )
        )

    # Footer: a bare page number at the bottom.
    while lines and lines[-1].top > FOOTER_TOP and _FOOTER_TEXT.match(strip_markers(lines[-1].text)):
        result.footer.insert(0, lines.pop())

    # Header: running title ("12 THE CONSTITUTION OF INDIA") and running part line
    # ("(Part III.—Fundamental Rights)") in the top band. Part-opening pages have no
    # running header, and some tables start inside the band, so match the shape.
    while lines and lines[0].top < HEADER_BOTTOM and _HEADER_TEXT.match(lines[0].text):
        result.header.append(lines.pop(0))

    start = _footnote_zone_start(lines, body_size)
    result.body = lines[:start]
    zone = lines[start:]
    # Overlay artefacts sit in or just above the footnote zone.
    while result.body and _OVERLAY_ARTEFACT.match(result.body[-1].text):
        result.artefacts.append(result.body.pop())
    result.artefacts.extend(ln for ln in zone if _OVERLAY_ARTEFACT.match(ln.text))
    zone = [ln for ln in zone if not _OVERLAY_ARTEFACT.match(ln.text)]
    if zone:
        tokens = [n for ln in result.body for n in re.findall(r"\{\^(\d+)\}", ln.text)]
        # Include prefixes: "{^21}" may be marker 2 merged with a small number "1".
        referenced = {int(t[:k]) for t in tokens for k in range(1, len(t) + 1)}
        _split_small_zone(zone, result, referenced)
    _split_merged_markers(result)
    return result


def _split_merged_markers(page: Page) -> None:
    """Split a marker merged with a small-type number, e.g. ``{^21}`` -> ``{^2}1``.

    Sixth Schedule paragraph numbers are set as small as footnote markers, so a
    marker "2" followed by paragraph number "1." is read as one marker "21".
    A marker larger than the page's footnote count is split at the longest prefix
    that is a valid footnote number.
    """
    count = len(page.footnotes)

    def fix(m: re.Match[str]) -> str:
        """Rewrite one marker token if it cannot be a footnote on this page."""
        token = m.group(1)
        if token.startswith("*") or int(token) <= count:
            return m.group(0)
        for cut in range(len(token) - 1, 0, -1):
            if 1 <= int(token[:cut]) <= count:
                return "{^" + token[:cut] + "}" + token[cut:]
        return m.group(0)

    for ln in page.body:
        ln.text = _MARKER_TOKEN.sub(fix, ln.text)


def _footnote_zone_start(lines: list[Line], body_size: float) -> int:
    """Return the index where the footnote/note zone begins (len(lines) if none).

    Footnotes are found structurally rather than by font size alone, because some
    pages set their body in the same size as the footnotes. The zone starts at the
    bottom-most "1." line that sits at the zone's left edge and whose number is
    referenced by a marker above it. Small-type notes that start with a symbol
    marker directly above that line (or at the bottom with no footnotes) join it.
    """
    start = len(lines)
    for i in range(len(lines) - 1, -1, -1):
        ln = lines[i]
        m = _FOOTNOTE_START.match(ln.text)
        below = [o.x0 for o in lines[i + 1 :] if not _OVERLAY_ARTEFACT.match(o.text)]
        if m and m.group(1) == "1" and ln.x0 <= min(below, default=ln.x0) + 12:
            above = " ".join(o.text for o in lines[:i])
            if "{^1}" in above:
                start = i
                break
    # Extend upward over small-type note lines that begin with a symbol marker.
    k = start
    while k > 0 and 0 < lines[k - 1].size < body_size - 0.4:
        k -= 1
    note_start = next((j for j in range(k, start) if _is_note_start(lines[j].text)), None)
    return note_start if note_start is not None else start


def _split_small_zone(zone: list[Line], result: Page, referenced: set[int]) -> None:
    """Group footnote-zone lines into numbered footnotes and un-numbered notes.

    A line only opens footnote n if the body references {^n}; this keeps wrapped
    text such as "(1987) / 1 S.C.C. 362" inside the note it belongs to.
    """
    expected = 1
    current: Footnote | Note | None = None
    for ln in zone:
        m = _FOOTNOTE_START.match(ln.text)
        # Footnotes are numbered 1..n per page; requiring the next expected number
        # keeps wrapped lines that happen to start with a number as continuations.
        if m and int(m.group(1)) == expected and expected in referenced:
            current = Footnote(page=result.index, number=expected, text=ln.text[m.end() :].strip())
            result.footnotes.append(current)
            expected += 1
        elif _is_note_start(ln.text):
            m = re.match(r"^(?:\{\^(\*+)\}|(\*+))\s*", ln.text)
            symbol = (m.group(1) or m.group(2)) if m else ""
            current = Note(page=result.index, text=ln.text[m.end() if m else 0 :].strip(), symbol=symbol)
            result.notes.append(current)
        elif current is not None:
            current.text = _join(current.text, ln.text)
        else:
            current = Note(page=result.index, text=ln.text)
            result.notes.append(current)


def _is_note_start(text: str) -> bool:
    """Return True for a small-type note line that begins with an asterisk-style symbol."""
    return text.startswith("{^*") or text.startswith("*")


def _join(a: str, b: str) -> str:
    """Join two wrapped lines, undoing end-of-line hyphenation of words."""
    if a.endswith("-") and b[:1].islower():
        return a[:-1] + b
    return f"{a} {b}"


def extract(pdf_path: Path, first_page: int = 0, last_page: int | None = None) -> list[Page]:
    """Extract and classify pages [first_page, last_page) of the PDF."""
    with pdfplumber.open(pdf_path) as pdf:
        pages = pdf.pages[first_page:last_page]
        result = [extract_page(p, first_page + i) for i, p in enumerate(pages)]
    _merge_footnote_continuations(result)
    return result


_CONTINUE = re.compile(r"^\(?\s*Foot-?\s?note\s+Contin", re.I)


def _merge_footnote_continuations(pages: list[Page]) -> None:
    """Move whole-page footnote continuations back into the footnote they continue.

    A long footnote (the Sixth Schedule's Assam modifications, which quote
    paragraphs 3A and 3B) runs over following pages labelled "(Foot-note
    Continue)". Those pages are set entirely in small type; their leading
    small-type lines are appended to the last footnote before them.
    """
    continuing = False
    last_footnote: Footnote | None = None
    for page in pages:
        starts = bool(page.body) and bool(_CONTINUE.match(page.body[0].text))
        if (starts or continuing) and last_footnote is not None and page.body and page.body[0].size < 13.5:
            k = 0
            while k < len(page.body) and page.body[k].size < 13.5:
                text = page.body[k].text
                if not _CONTINUE.match(text):
                    last_footnote.text = _join(last_footnote.text, text)
                k += 1
            page.body = page.body[k:]
            continuing = not page.body
        else:
            continuing = False
        if page.footnotes:
            last_footnote = page.footnotes[-1]
