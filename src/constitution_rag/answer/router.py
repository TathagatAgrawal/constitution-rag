"""Deterministic routing of questions that should not go to the language model.

Handled here, without any API call:

- references to provisions that do not exist ("Article 400");
- pure look-ups ("What does Article 21 say?"), answered with the text itself;
- curated concepts that are not in the text ("basic structure", "right to privacy");
- ambiguous questions with known choices ("what happens in an emergency?").

Personal legal-advice questions are flagged so the generator explains only the
general provisions. Everything else goes to retrieval and generation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from constitution_rag.retrieval.refparser import Reference

# Concepts people often attribute to the text that come from court decisions or
# elsewhere. Each maps to (explanation, closest provisions in the text).
NOT_IN_TEXT: dict[str, tuple[str, list[str]]] = {
    r"\bbasic structure\b": (
        "The text of the Constitution does not use the phrase “basic structure”. The basic structure doctrine was "
        "developed by the courts when interpreting Parliament’s power to amend the Constitution, and Anuchhed does "
        "not cover court decisions yet.",
        ["art:368:cl:1"],
    ),
    r"\bright to privacy\b|\bprivacy\b": (
        "The text of the Constitution does not explicitly mention a right to privacy. That right comes from how "
        "courts have interpreted the Constitution, and Anuchhed does not cover court decisions yet.",
        ["art:21"],
    ),
    r"\bcollegium\b": (
        "The text of the Constitution does not mention a “collegium”. The collegium system of appointing judges was "
        "developed by court decisions, which Anuchhed does not cover yet.",
        ["art:124:cl:2", "art:217:cl:1"],
    ),
    r"\binternet\b|\bwi-?fi\b": (
        "The text of the Constitution does not mention the internet or Wi-Fi.",
        [],
    ),
}

_EMERGENCY = re.compile(r"\bemergenc(y|ies)\b", re.I)
_EMERGENCY_SPECIFIC = re.compile(
    r"\b(national|financial|president'?s rule|state emergency|352|356|360|kinds|types|three|war|aggression)\b", re.I
)
CLARIFY_EMERGENCY = [
    (
        "National emergency",
        "What does the Constitution say about a Proclamation of Emergency under Article 352?",
        "art:352",
    ),
    (
        "Failure of constitutional machinery in a State",
        "What happens under Article 356 when constitutional machinery fails in a State?",
        "art:356",
    ),
    ("Financial emergency", "What does Article 360 say about a financial emergency?", "art:360"),
]

_FIRST_PERSON = re.compile(r"\b(i|i'm|im|i am|i've|my|me|we|our|us)\b", re.I)
_ADVICE = re.compile(
    r"\b(should i|what should|what can i|can i|how (do|can) i|help me|advise|sue|file (a|an)|my case|lawyer|"
    r"arrested|evict|fired|dismissed|police (took|arrested)|landlord|employer|boss|husband|wife)\b",
    re.I,
)
_LOOKUP_WORDS = set(
    """what does do is are say says said read out show me quote give text of the a an full whole please
    article articles art provision clause sub-clause schedule entry list part about tell contain contains
    mean means meaning""".split()
)


@dataclass
class Route:
    """The routing decision for a question."""

    kind: str  # nonexistent | lookup | not_in_text | clarify | advice | general
    references: list[Reference] = field(default_factory=list)
    message: str = ""
    related: list[str] = field(default_factory=list)
    options: list[tuple[str, str, str]] = field(default_factory=list)


def route(question: str, references: list[Reference]) -> Route:
    """Decide how to handle a question, given its resolved references."""
    missing = [r for r in references if not r.exists and r.mention.kind in ("article", "schedule", "part")]
    if missing:
        notes = "; ".join(r.note for r in missing)
        related = [pid for r in missing for pid in r.related]
        return Route("nonexistent", references, notes, related)

    found = [r for r in references if r.exists and r.id and not r.id.startswith("amend:")]
    words = [w.lower() for w in re.findall(r"[A-Za-z]+(?:-[A-Za-z]+)*", question)]
    leftover = [w for w in words if w not in _LOOKUP_WORDS and len(w) > 1]
    if len(found) == 1 and not leftover:
        return Route("lookup", references, related=[found[0].id])

    for pattern, (message, related) in NOT_IN_TEXT.items():
        if re.search(pattern, question, re.I):
            return Route("not_in_text", references, message, related)

    if _EMERGENCY.search(question) and not _EMERGENCY_SPECIFIC.search(question) and not found:
        return Route(
            "clarify",
            references,
            "The Constitution provides for three kinds of emergency. Which one do you mean?",
            options=CLARIFY_EMERGENCY,
        )

    if _FIRST_PERSON.search(question) and _ADVICE.search(question):
        return Route("advice", references)

    return Route("general", references)
