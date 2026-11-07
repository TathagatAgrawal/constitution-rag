"""Assemble retrieved provisions into ID-tagged context blocks for the model.

Retrieval works on small units (clauses); the model gets the whole Article when it
is short enough ("small-to-big"), so it sees provisos and neighbouring clauses.
Each line of TEXT starts with its own provision id, so the model can cite the
exact clause ("art:19:cl:1:sub:a") rather than a whole Article.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from constitution_rag.corpus import Corpus

CONTAINERS = ("part", "chapter", "schedule", "schedule_part", "schedule_list")
EXPAND_LIMIT_CHARS = 3000
MAX_EVENTS = 4


@dataclass
class Block:
    """One provision shown to the model."""

    id: str
    text: str
    citable: set[str] = field(default_factory=set)


def _lines(corpus: Corpus, pid: str, citable: set[str]) -> list[str]:
    """Return "<id> text" lines for a provision and its descendants."""
    row = corpus.get(pid)
    out = []
    if row["text"]:
        out.append(f"<{pid}> {row['text']}")
    citable.add(pid)
    for child in corpus.children.get(pid, []):
        out += _lines(corpus, child, citable)
    return out


def _block(corpus: Corpus, pid: str) -> Block:
    """Render one context block."""
    row = corpus.get(pid)
    citable: set[str] = set()
    lines = _lines(corpus, pid, citable)
    if not lines:  # an omitted provision with no text of its own
        lines = [f"<{pid}> ({row['display_ref']} has been omitted.)"]
    events = [e["text"] for e in corpus.subtree_events(pid) if e["instrument"] or e["action"].startswith("pending")]
    heading = row["heading"] or corpus.get(corpus.unit_of(pid))["heading"]
    parts = [
        f"[{pid}] {row['display_ref']}" + (f" — {heading}" if heading else ""),
        f"WHERE: {corpus.breadcrumb_short(pid) or row['display_ref']}",
        f"STATUS: {corpus.status_label(pid)}",
    ]
    if events:
        parts.append("AMENDMENT NOTES: " + " | ".join(events[:MAX_EVENTS]))
    parts.append("TEXT:")
    parts += lines
    return Block(pid, "\n".join(parts), citable)


def build_context(
    corpus: Corpus, provision_ids: list[str], max_blocks: int = 8, budget_chars: int = 24000
) -> list[Block]:
    """Turn ranked provision ids into de-duplicated context blocks within a character budget."""
    blocks: list[Block] = []
    covered: set[str] = set()
    used = 0
    for pid in provision_ids:
        row = corpus.get(pid)
        if row is None or pid in covered:
            continue
        target = pid
        if row["kind"] in CONTAINERS:
            if len(row["full_text"]) > EXPAND_LIMIT_CHARS:
                continue
        else:
            unit = corpus.unit_of(pid)
            if len(corpus.full_text(unit)) <= EXPAND_LIMIT_CHARS:
                target = unit
        if target in covered:
            continue
        block = _block(corpus, target)
        if used + len(block.text) > budget_chars and blocks:
            continue
        blocks.append(block)
        covered |= block.citable
        used += len(block.text)
        if len(blocks) >= max_blocks:
            break
    return blocks
