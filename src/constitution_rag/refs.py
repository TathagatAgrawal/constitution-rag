"""Human-readable citation strings for provision ids.

Citations are generated from the database, never written by the language model,
so "Article 19(1)(a)" or "Seventh Schedule, List II, Entry 2" is always formatted
the same way and always points at a real provision.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol

SCHEDULE_NAMES = [
    "First",
    "Second",
    "Third",
    "Fourth",
    "Fifth",
    "Sixth",
    "Seventh",
    "Eighth",
    "Ninth",
    "Tenth",
    "Eleventh",
    "Twelfth",
]
_ORDINAL_WORDS = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth"]


class NodeLike(Protocol):
    """The fields of a provision that citation formatting needs."""

    id: str
    kind: str
    number: str
    parent_id: str | None
    children: list[str]


def _proviso_name(node: NodeLike, nodes: Mapping[str, NodeLike]) -> str:
    """Return "proviso" or "second proviso" depending on sibling provisos."""
    parent = nodes[node.parent_id] if node.parent_id else None
    if parent is None:
        return node.kind
    siblings = [c for c in parent.children if nodes[c].kind == node.kind]
    if len(siblings) <= 1:
        return node.kind.capitalize() if node.kind == "explanation" else node.kind
    idx = siblings.index(node.id)
    word = _ORDINAL_WORDS[idx] if idx < len(_ORDINAL_WORDS) else f"{idx + 1}th"
    name = f"{word} {node.kind}"
    return name if node.kind == "proviso" else f"{word.capitalize()} Explanation"


def display_ref(node_id: str, nodes: Mapping[str, NodeLike]) -> str:
    """Return the conventional citation for a provision id."""
    node = nodes[node_id]
    kind = node.kind
    if kind == "preamble":
        return "Preamble"
    if kind == "part":
        return f"Part {node.number}"
    if kind == "chapter":
        parent = nodes[node.parent_id] if node.parent_id else None
        return f"{display_ref(parent.id, nodes)}, Chapter {node.number}" if parent else f"Chapter {node.number}"
    if kind == "appendix":
        return f"Appendix {node.number}"
    if kind == "schedule":
        return f"{SCHEDULE_NAMES[int(node.number) - 1]} Schedule"
    if kind in ("schedule_part", "schedule_list"):
        label = "List" if kind == "schedule_list" else "Part"
        return f"{display_ref(node.parent_id, nodes)}, {label} {node.number}"
    if kind in ("entry", "paragraph", "form"):
        label = {"entry": "Entry", "paragraph": "paragraph", "form": "Form"}[kind]
        parent = nodes[node.parent_id]
        # Schedule paragraphs are numbered across the whole Schedule, so the
        # Part is left out ("Fifth Schedule, paragraph 3"); List entries keep it.
        base = parent if parent.kind != "schedule_part" or kind == "entry" else nodes[parent.parent_id]
        return f"{display_ref(base.id, nodes)}, {label} {node.number}"
    if kind == "article":
        return f"Article {node.number}"
    if kind in ("clause", "subclause", "item"):
        parent_ref = display_ref(node.parent_id, nodes)
        parent = nodes[node.parent_id]
        if parent.kind in ("proviso", "explanation"):
            return f"{parent_ref}, ({node.number})"
        if parent.kind in ("paragraph", "entry", "form") and kind == "clause":
            return f"{parent_ref}({node.number})"
        return f"{parent_ref}({node.number})"
    if kind in ("proviso", "explanation"):
        parent_ref = display_ref(node.parent_id, nodes)
        return f"{_proviso_name(node, nodes)} to {parent_ref}"
    return node_id


def breadcrumb(node_id: str, nodes: Mapping[str, NodeLike], headings: Mapping[str, str]) -> str:
    """Return a context path like "Part III — Fundamental Rights > Article 21A — Right to education".

    Container levels use short labels ("Chapter IV", "List II") because the full
    citation already appears once at the end of the path.
    """
    short = {
        "part": lambda n: f"Part {n.number}",
        "chapter": lambda n: f"Chapter {n.number}",
        "schedule": lambda n: f"{SCHEDULE_NAMES[int(n.number) - 1]} Schedule",
        "schedule_part": lambda n: f"Part {n.number}",
        "schedule_list": lambda n: f"List {n.number}",
        "appendix": lambda n: f"Appendix {n.number}",
        "preamble": lambda n: "Preamble",
    }
    labels: list[str] = []
    current = nodes[node_id].parent_id
    while current:
        node = nodes[current]
        if node.kind in short:
            label = short[node.kind](node)
        elif node.kind in ("article", "paragraph", "entry", "form"):
            label = display_ref(current, nodes)
        else:
            current = node.parent_id
            continue
        heading = headings.get(current, "")
        labels.append(f"{label} — {heading}" if heading else label)
        current = node.parent_id
    own = display_ref(node_id, nodes)
    heading = headings.get(node_id, "")
    labels.reverse()
    labels.append(f"{own} — {heading}" if heading else own)
    return " > ".join(labels)
