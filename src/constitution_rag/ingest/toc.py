"""Parse the edition's table of contents and reconcile it with the parsed body.

The contents list every Article number, including ones whose text is absent from
the body because a whole Part was omitted (e.g. Article 238 in Part VII). It is
used as a checklist and to create stubs for such Articles.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from constitution_rag.ingest.extract import Page
from constitution_rag.ingest.structure import Provision, plain

_TOC_ARTICLE = re.compile(r"^\[?\s*(\d{1,3})\s?-?\s?([A-Z]{0,3})\s?\.\s+(.*)$")
_TOC_PART = re.compile(r"^\[?PART ([IVXL]+[A-C]?)\b")


@dataclass
class TocEntry:
    """One Article listed in the contents."""

    number: str
    heading: str
    part: str


def parse_toc(pages: list[Page], last_page: int = 30) -> list[TocEntry]:
    """Return Articles listed in the contents pages, in order, with their Part."""
    entries: list[TocEntry] = []
    part = ""
    for page in pages[: last_page + 1]:
        for line in page.body + page.header:
            text = plain(line.text).strip()
            # "243-I.", "243Z-O.", "371B ." -> "243I.", "243ZO.", "371B."
            text = re.sub(r"^(\[?\s*\d{1,3}[A-Z]?)\s?-\s?([A-Z]{1,2})", r"\1\2", text)
            text = re.sub(r"^(\[?\s*\d{1,3}[A-Z]{0,3})\s+\.", r"\1.", text)
            if m := _TOC_PART.match(text):
                part = m.group(1)
                continue
            m = _TOC_ARTICLE.match(text)
            if m and line.x0 < 120 and part:
                entries.append(TocEntry(number=m.group(1) + m.group(2), heading=m.group(3).strip(" .]"), part=part))
            elif entries and line.x0 >= 120 and not _TOC_PART.match(text) and not text.isupper():
                # Wrapped heading line.
                entries[-1].heading = f"{entries[-1].heading} {text}".strip(" .]")
    return entries


def reconcile(nodes: dict[str, Provision], toc: list[TocEntry]) -> dict[str, list[str]]:
    """Compare body Articles with the contents and add stubs for missing ones.

    A contents entry absent from the body becomes an omitted Article stub under
    its Part (its text only exists in footnotes/notes). Returns a report of
    differences for the validation step.
    """
    body = {n.number for n in nodes.values() if n.kind == "article"}
    listed = {e.number for e in toc}
    added: list[str] = []
    for entry in toc:
        if entry.number in body:
            continue
        part = nodes.get(f"part:{entry.part}")
        stub = Provision(
            id=f"art:{entry.number}",
            kind="article",
            number=entry.number,
            heading=entry.heading,
            parent_id=part.id if part else None,
            part=entry.part,
            status="omitted" if "Omitted" in entry.heading else "in_force",
            page_start=part.page_start if part else 0,
            page_end=part.page_end if part else 0,
            order=part.order if part else 0,
        )
        stub.heading = stub.heading.replace("Omitted", "").strip(" .—[]") or f"Article {entry.number}"
        nodes[stub.id] = stub
        if part:
            part.children.append(stub.id)
        added.append(entry.number)
    return {
        "toc_only_added_as_stubs": added,
        "body_only": sorted(body - listed),
        "toc_count": [str(len(toc))],
        "body_count": [str(len(body))],
    }
