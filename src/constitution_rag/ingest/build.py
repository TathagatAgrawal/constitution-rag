"""End-to-end corpus build: PDF -> provisions + amendment events -> SQLite + report.

Run via ``constitution-rag ingest``. The validation report lists every check the
design requires (marker/footnote consistency, contents reconciliation, amendment
numbers within the edition's stated range, empty or orphaned provisions), so a
regression in parsing shows up as a changed report rather than a silent error.
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from constitution_rag import store
from constitution_rag.ingest.extract import extract
from constitution_rag.ingest.footnotes import AmendmentEvent, interpret, interpret_pages
from constitution_rag.ingest.sources import PRIMARY, Source, fetch
from constitution_rag.ingest.structure import Provision, parse, plain
from constitution_rag.ingest.toc import parse_toc, reconcile
from constitution_rag.refs import breadcrumb, display_ref
from constitution_rag.retrieval.chunker import Chunker, write_chunks

PARSER_VERSION = "1"
UNIT_KINDS = {"preamble", "article", "paragraph", "entry", "form", "appendix"}
_OMITTED_BODY = re.compile(r"^[\[\](\w.)\s]*?[*\s]{3,}[\]\s.]*$")


def clean_heading(heading: str) -> str:
    """Return a display heading without markers or amendment brackets."""
    text = re.sub(r"\s+", " ", plain(heading)).strip()
    text = text.replace("[", "").replace("]", "").strip(" .—")
    if text.endswith(" etc"):
        text += "."
    return text


def clean_text(text: str) -> str:
    """Return provision text with markers removed and whitespace normalised."""
    return re.sub(r"\s+", " ", plain(text)).strip()


def _depth(node: Provision, nodes: dict[str, Provision]) -> int:
    """Return the node's depth in the tree (roots are 0)."""
    depth, current = 0, node.parent_id
    while current:
        depth += 1
        current = nodes[current].parent_id
    return depth


def _full_text(node_id: str, nodes: dict[str, Provision]) -> str:
    """Return a node's own text followed by its descendants' texts, in order."""
    node = nodes[node_id]
    parts = [clean_text(node.text)] if node.text.strip() else []
    for child in node.children:
        sub = _full_text(child, nodes)
        if sub:
            parts.append(sub)
    return "\n".join(parts)


def add_inline_omissions(nodes: dict[str, Provision], events: dict[str, AmendmentEvent]) -> None:
    """Turn "Omitted by the ... Act" printed in a provision's own text into an event.

    Omitted Articles such as Article 31 state their omission inline instead of in
    a footnote; recording it as an event gives them the same amendment history.
    """
    for node in nodes.values():
        own = clean_text(node.text)
        if node.status == "omitted" and re.search(r"\b[Oo]mitted by\b", own):
            ev = interpret(f"inline.{node.id}", "inline", node.page_start, own, "")
            events[ev.id] = ev
            node.text = node.text + "{^" + ev.id + "}"


def derive_status(nodes: dict[str, Provision], events: dict[str, AmendmentEvent]) -> dict[str, bool]:
    """Set omitted status from text and return which nodes have pending changes."""
    pending: dict[str, bool] = {}
    for node in nodes.values():
        own = clean_text(node.text)
        if node.status != "omitted" and own and _OMITTED_BODY.match(own) and not node.children:
            node.status = "omitted"
        flags = [events[m] for m in node.markers() if m in events]
        pending[node.id] = any(e.action.startswith("pending_") or e.effect == "not_in_force" for e in flags)
    return pending


def load_review(path: Path) -> dict[str, str]:
    """Load hand-reviewed source quirks: provision id -> reason it is unverified."""
    if not path.exists():
        return {}
    data = json.loads(path.read_text())
    return {item["id"]: item["reason"] for item in data.get("unverified", [])}


def validate(
    nodes: dict[str, Provision],
    events: dict[str, AmendmentEvent],
    toc_report: dict[str, list[str]],
    source: Source,
    reviewed: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Run the corpus invariants and return a JSON-serialisable report."""
    referenced = {m for n in nodes.values() for m in n.markers()}
    dangling = sorted(m for m in referenced if m not in events and "*" not in m)
    # Symbol markers ("*", "**") whose note sits on another page or is decorative.
    unresolved_notes = sorted(m for m in referenced if m not in events and "*" in m)
    unreferenced = sorted(
        e for e, ev in events.items() if e not in referenced and ev.source == "footnote" and ev.page >= 31
    )
    max_amendment = max((e.amendment_no or 0) for e in events.values())
    over = sorted({e.amendment_no for e in events.values() if (e.amendment_no or 0) > source.latest_amendment})
    numbers = {(n.parent_id, n.number) for n in nodes.values()}
    empty_units = sorted(
        n.id
        for n in nodes.values()
        if n.kind in UNIT_KINDS
        and not n.text.strip()
        and not n.children
        and n.status != "omitted"
        # Third Schedule forms III and VII only group their sub-forms IIIA/IIIB.
        and not (n.kind == "form" and (n.parent_id, n.number + "A") in numbers)
    )
    reviewed = reviewed or {}
    dedup = sorted(n.id for n in nodes.values() if "~" in n.id and n.id not in reviewed)
    articles = [n for n in sorted(nodes.values(), key=lambda n: n.order) if n.kind == "article" and n.page_start]

    def key(num: str) -> tuple[int, str]:
        """Sort key for Article numbers like 243ZH."""
        m = re.match(r"(\d+)(.*)", num)
        return (int(m.group(1)), m.group(2)) if m else (0, num)

    out_of_order = [
        f"{a.number} after {b.number}"
        for b, a in zip(articles, articles[1:], strict=False)
        if key(a.number) < key(b.number)
    ]
    checks = {
        "markers_without_footnote": dangling,
        "footnotes_without_marker": unreferenced,
        "amendment_numbers_above_edition": over,
        "empty_units": empty_units,
        "duplicate_ids_suffixed": dedup,
        "articles_out_of_order": out_of_order,
        "toc_body_only": toc_report["body_only"],
    }
    return {
        "edition": source.edition_date,
        "counts": dict(Counter(n.kind for n in nodes.values())),
        "events": dict(Counter(e.action for e in events.values())),
        "max_amendment_no": max_amendment,
        "garbled_footnotes_repaired": sorted(e.id for e in events.values() if e.garbled),
        "toc": toc_report,
        "warnings": {"unresolved_note_markers": unresolved_notes},
        "reviewed_unverified": reviewed,
        "checks": checks,
        "passed": all(not v for k, v in checks.items() if k != "toc_body_only"),
    }


def report_markdown(report: dict[str, Any]) -> str:
    """Render the validation report as Markdown for review in CI artefacts."""
    lines = [f"# Corpus validation — edition {report['edition']}", ""]
    lines.append(f"**Overall: {'PASS' if report['passed'] else 'FAIL'}**")
    lines.append("")
    lines.append("| Kind | Count |")
    lines.append("|---|---|")
    lines += [f"| {k} | {v} |" for k, v in sorted(report["counts"].items())]
    lines += ["", f"Highest amendment number in footnotes: {report['max_amendment_no']}", ""]
    lines.append(f"Garbled footnotes repaired: {', '.join(report['garbled_footnotes_repaired']) or 'none'}")
    lines.append(
        f"Contents-only Articles added as stubs: {', '.join(report['toc']['toc_only_added_as_stubs']) or 'none'}"
    )
    for name, items in report["warnings"].items():
        lines.append(f"Warning — {name}: {', '.join(items) or 'none'}")
    for pid, reason in report["reviewed_unverified"].items():
        lines.append(f"Reviewed, kept unverified — `{pid}`: {reason}")
    lines += ["", "| Check | Result |", "|---|---|"]
    for name, items in report["checks"].items():
        lines.append(f"| {name} | {'ok' if not items else f'{len(items)}: ' + ', '.join(map(str, items[:15]))} |")
    return "\n".join(lines) + "\n"


def build(
    pdf: Path | None = None,
    out_dir: Path = Path("data/build"),
    source: Source = PRIMARY,
    review_path: Path = Path("data/review.json"),
) -> dict[str, Any]:
    """Build the corpus database and validation report; return the report."""
    reviewed = load_review(review_path)
    pdf = pdf or fetch(source, Path("data/raw"))
    pages = extract(pdf)
    nodes = parse(pages)
    toc_report = reconcile(nodes, parse_toc(pages))
    events = interpret_pages(pages)
    add_inline_omissions(nodes, events)
    pending = derive_status(nodes, events)

    headings = {i: clean_heading(n.heading) for i, n in nodes.items()}
    rows = []
    links: list[tuple[str, str]] = []
    for node in sorted(nodes.values(), key=lambda n: n.order):
        rows.append(
            {
                "id": node.id,
                "kind": node.kind,
                "number": node.number,
                "display_ref": display_ref(node.id, nodes),
                "heading": headings[node.id],
                "breadcrumb": breadcrumb(node.id, nodes, headings),
                "text_marked": re.sub(r"\s+", " ", node.text).strip(),
                "text": clean_text(node.text),
                "full_text": _full_text(node.id, nodes),
                "parent_id": node.parent_id,
                "ord": node.order,
                "depth": _depth(node, nodes),
                "part": node.part,
                "chapter": node.chapter,
                "grp": node.group,
                "schedule": node.schedule,
                "page_start": node.page_start,
                "page_end": node.page_end,
                "status": node.status,
                "has_pending": int(pending.get(node.id, False)),
                "verified": int(node.id not in reviewed),
            }
        )
        links += [(node.id, m) for m in node.markers() if m in events]

    report = validate(nodes, events, toc_report, source, reviewed)
    meta = {
        "edition": source.edition_date,
        "title": source.title,
        "source_url": source.url,
        "source_sha256": source.sha256,
        "latest_amendment": str(source.latest_amendment),
        "parser_version": PARSER_VERSION,
        "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    db = out_dir / f"corpus-{source.edition_date}.sqlite"
    store.write(db, meta, rows, events.values(), links)
    con = sqlite3.connect(db)
    try:
        chunks = Chunker(con).chunks()
        write_chunks(con, chunks)
    finally:
        con.close()
    report["chunks"] = {
        "count": len(chunks),
        "by_level": dict(Counter(c.level for c in chunks)),
        "max_tokens_est": max(c.token_est for c in chunks),
    }
    store.dump_json(report, out_dir / f"validation-{source.edition_date}.json")
    (out_dir / f"validation-{source.edition_date}.md").write_text(report_markdown(report))
    report["database"] = str(db)
    return report
