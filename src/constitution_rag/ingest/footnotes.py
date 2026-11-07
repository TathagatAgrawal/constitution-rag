"""Interpret footnotes and notes into structured amendment events.

Footnotes record every textual change: "Subs. by the Constitution (Forty-second
Amendment) Act, 1976, s. 2, for ... (w.e.f. 3-1-1977)". This module extracts the
action, amending instrument, amendment number, section, and commencement, and
resolves "ibid." against the most recent named instrument in document order.
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from datetime import date

from constitution_rag.ingest.extract import Footnote, Note, Page

_UNITS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}
_ORDINALS = {
    "first": 1,
    "second": 2,
    "third": 3,
    "fourth": 4,
    "fifth": 5,
    "sixth": 6,
    "seventh": 7,
    "eighth": 8,
    "ninth": 9,
    "tenth": 10,
    "eleventh": 11,
    "twelfth": 12,
    "thirteenth": 13,
    "fourteenth": 14,
    "fifteenth": 15,
    "sixteenth": 16,
    "seventeenth": 17,
    "eighteenth": 18,
    "nineteenth": 19,
    "twentieth": 20,
    "thirtieth": 30,
    "fortieth": 40,
    "fiftieth": 50,
    "sixtieth": 60,
    "seventieth": 70,
    "eightieth": 80,
    "ninetieth": 90,
}

_CAA = re.compile(r"[Cc]onstitution\s*\(([A-Za-z\- ]+?)\s+Amendment\)\s*Act,?\s*(\d{4})")
_INSTRUMENT = re.compile(
    r"\bby\s+(?:the\s+)?(?P<name>[A-Z][^;]*?(?:Act|Order|Regulation|Ordinance)s?(?:,)?\s*\d{4}"
    r"(?:\s*\(\s*\d+\s+of\s+\d{4}\s*\))?)"
)
_SECTION = re.compile(r"\bss?\.\s?(\d+[A-Z]?(?:\s?\([0-9a-z]+\))*(?:\s+and\s+(?:the\s+)?[A-Z][a-z]*\.?\s*Sch\.?)?)")
_WEF = re.compile(r"w\.?\s?e\.?\s?f\.?\s*(\d{1,2})\s*-\s*(\d{1,2})\s*-\s*(\d{4})")
_NOT_NOTIFIED = re.compile(r"(date\s+(?:yet\s+)?(?:not|to\s+be)\s+notif|yet to be notified|not notifed)", re.I)
_FOR = re.compile(
    r"\bfor\s+(“[^”]*”|\"[^\"]*\"|certain words|the words[^(]*?|cl(?:s)?\.\s*\([^)]*\)[^(]*?|"
    r"sub-clause\s*\([^)]*\)|art(?:s)?\.\s*[\dA-Z]+|entry\s+\d+[A-Z]?|the proviso|marginal heading)"
    r"(?=\s*\(w\.e\.f|\s*\(with|\s*\(date|,|\.|$)"
)
# Text of a superseded footnote printed over its correction on the 106th Amendment pages.
_OVERLAY = "(dateyettobenotified)."
_OVERLAY_TAIL = re.compile(r"^\d{4},?s\.\d+\(w\.e\.f\.\d{1,2}-\d{1,2}-\d{4}\)\.?$")


@dataclass
class AmendmentEvent:
    """One interpreted footnote or note."""

    id: str
    source: str  # "footnote" | "note"
    page: int
    action: str
    instrument: str
    instrument_kind: str
    amendment_no: int | None
    section: str
    wef: str | None
    effect: str  # in_force | not_in_force | retrospective | unknown
    replaced: str
    text: str
    raw: str
    garbled: bool = False
    struck_down: bool = False


def ordinal_to_int(words: str) -> int | None:
    """Convert an amendment ordinal such as "One Hundred and Sixth" to 106."""
    tokens = re.sub(r"[-\s]+", " ", words.lower()).replace(" and ", " ").split()
    total, current = 0, 0
    seen = False
    for tok in tokens:
        if tok in ("hundred", "hundredth"):
            current = (current or 1) * 100
            seen = True
        elif tok in _UNITS:
            current += _UNITS[tok]
            seen = True
        elif tok in _ORDINALS:
            current += _ORDINALS[tok]
            seen = True
        else:
            return None
    total += current
    return total if seen else None


def deinterleave_overlay(text: str) -> str | None:
    """Recover footnote text that the PDF overprints with "(date yet to be notified)".

    The visible text is the correct tail (e.g. "2023, s. 2 (w.e.f. 16-4-2026).")
    interleaved character by character with the stale overlay. Removing the overlay
    as a subsequence and checking the remainder against the expected shape recovers
    it deterministically; None means no valid split exists.
    """
    m = re.search(r"\d{3,4}\s*\(", text)
    if not m:
        return None
    head, tail = text[: m.start()], text[m.start() :].replace(" ", "")
    sys.setrecursionlimit(max(sys.getrecursionlimit(), 5000))

    def rec(i: int, j: int, acc: str) -> str | None:
        """Assign tail[i:] to the overlay or the remainder; return a valid remainder."""
        if i == len(tail):
            return acc if j == len(_OVERLAY) and _OVERLAY_TAIL.match(acc) else None
        if j < len(_OVERLAY) and tail[i] == _OVERLAY[j]:
            found = rec(i + 1, j + 1, acc)
            if found:
                return found
        return rec(i + 1, j, acc + tail[i])

    rest = rec(0, 0, "")
    if rest is None:
        return None
    rest = re.sub(r"^(\d{4}),?s\.(\d+)\(w\.e\.f\.", r"\1, s. \2 (w.e.f. ", rest)
    return f"{head}{rest}"


def _action(text: str) -> str:
    """Classify what a footnote says happened, by the earliest action word in it.

    "Subs. by ... for “Mysore”, which was inserted by ..." is a substitution, so
    the first action mentioned wins rather than a fixed priority order.
    """
    t = text.lower()
    patterns = {
        # The edition sometimes spaces glyphs apart: "i ns .".
        "inserted": r"\bi\s?ns\s?\.|\binserted\b|\badded\b",
        "substituted": r"\bsubs?\.\s|\bsubstituted\b",
        "omitted": r"\bomitted\b|\bdeleted\b",
        "renumbered": r"\bre-?numbered\b|\bre-?lettered\b",
        "repealed": r"\brep\.\s+by\b|\brepealed\b",
    }
    found = [(m.start(), name) for name, pat in patterns.items() if (m := re.search(pat, t))]
    if found:
        action = min(found)[1]
    elif "amended in its application" in t or "made applicable" in t:
        action = "modified_application"
    elif re.search(r"struck down|declared invalid|unconstitutional and void", t):
        action = "judicial_note"
    elif t.startswith("see") or t.startswith("published") or "vide notifn" in t:
        action = "reference"
    elif t.startswith("now "):
        action = "superseded_figure"
    else:
        action = "other"
    # Enacted but not yet in force: "shall stand substituted/omitted/re-lettered".
    if "shall stand" in t:
        action = "pending_" + action
    return action


def interpret(id_: str, source: str, page: int, raw: str, last_instrument: str) -> AmendmentEvent:
    """Interpret one footnote/note text; last_instrument resolves "ibid."."""
    text = re.sub(r"\s+", " ", raw).strip()
    garbled = False
    if "Sixth Amendment" in text and not _WEF.search(text) and re.search(r"[a-z]\.[a-z]", text):
        fixed = deinterleave_overlay(text)
        if fixed:
            text, garbled = fixed, True
    caa = _CAA.search(text)
    inst = _INSTRUMENT.search(text)
    instrument, kind, number = "", "", None
    if caa:
        number = ordinal_to_int(caa.group(1))
        instrument = f"Constitution ({caa.group(1).strip()} Amendment) Act, {caa.group(2)}"
        kind = "constitution_amendment"
    elif inst:
        instrument = re.sub(r"\s+", " ", inst.group("name")).strip(" ,")
        kind = "order" if "Order" in instrument else "act"
    elif re.search(r"\bibid\b", text) and last_instrument:
        instrument = last_instrument
        caa2 = _CAA.search(instrument)
        number = ordinal_to_int(caa2.group(1)) if caa2 else None
        kind = "constitution_amendment" if caa2 else "act"
    wef = None
    if m := _WEF.search(text):
        d, mth, y = (int(x) for x in m.groups())
        try:
            wef = date(y, mth, d).isoformat()
        except ValueError:
            wef = None
    if _NOT_NOTIFIED.search(text) and not wef:
        effect = "not_in_force"
    elif "retrospective" in text.lower():
        effect = "retrospective"
    elif wef:
        effect = "in_force"
    else:
        effect = "unknown"
    section = ""
    if m := _SECTION.search(text):
        section = "s. " + m.group(1)
    replaced = ""
    if m := _FOR.search(text):
        replaced = m.group(1).strip()
    struck = bool(re.search(r"struck down|declared invalid|unconstitutional and void", text, re.I))
    return AmendmentEvent(
        id=id_,
        source=source,
        page=page,
        action=_action(text),
        instrument=instrument,
        instrument_kind=kind,
        amendment_no=number,
        section=section,
        wef=wef,
        effect=effect,
        replaced=replaced,
        text=text,
        raw=raw,
        garbled=garbled,
        struck_down=struck,
    )


def interpret_pages(pages: list[Page]) -> dict[str, AmendmentEvent]:
    """Interpret every footnote and note in document order, keyed by marker id.

    Footnote ids are ``page.number`` and note ids ``page.*`` (star count kept),
    matching the inline ``{^...}`` markers produced by the structure parser.
    """
    events: dict[str, AmendmentEvent] = {}
    last = ""
    for page in pages:
        items: list[tuple[str, str, Footnote | Note]] = [
            (f"{page.index}.{f.number}", "footnote", f) for f in page.footnotes
        ]
        items += [
            (f"{page.index}.{n.symbol}" if n.symbol else f"{page.index}.note{k}", "note", n)
            for k, n in enumerate(page.notes)
        ]
        for id_, source, item in items:
            ev = interpret(id_, source, page.index, item.text, last)
            # Only an instrument named in the text itself can be the target of a later "ibid.".
            if _CAA.search(ev.text) or _INSTRUMENT.search(ev.text):
                last = ev.instrument
            events[id_] = ev
    return events
