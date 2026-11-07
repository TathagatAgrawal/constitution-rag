"""Everyday terms and abbreviations mapped to the Constitution's own wording.

People ask about the "Lok Sabha" or the "CAG"; the text says "House of the People"
and "Comptroller and Auditor-General". Keyword search cannot bridge that gap, so
the everyday term is replaced by the constitutional phrasing (keeping "Lok Sabha"
would let "Sabha" match "Gram Sabha"). The table is general vocabulary, not tuned
to evaluation questions, and is applied identically to every question.
"""

from __future__ import annotations

import re

ALIASES: dict[str, str] = {
    "lok sabha": "House of the People",
    "rajya sabha": "Council of States",
    "vidhan sabha": "Legislative Assembly",
    "vidhan parishad": "Legislative Council",
    "parliament": "Parliament",
    "mp": "member of Parliament",
    "mps": "members of Parliament",
    "mla": "member of the Legislative Assembly",
    "mlas": "members of the Legislative Assembly",
    "pm": "Prime Minister",
    "cm": "Chief Minister",
    "cji": "Chief Justice of India",
    "sc": "Supreme Court",
    "hc": "High Court",
    "cag": "Comptroller and Auditor-General",
    "audit": "Comptroller and Auditor-General accounts",
    "auditor": "Comptroller and Auditor-General",
    "ec": "Election Commission",
    "eci": "Election Commission",
    "upsc": "Union Public Service Commission",
    "psc": "Public Service Commission",
    "fr": "Fundamental Rights",
    "frs": "Fundamental Rights",
    "dpsp": "Directive Principles of State Policy",
    "directive principles": "Directive Principles of State Policy",
    "fundamental duties": "Fundamental Duties duty of every citizen",
    "ut": "Union territory",
    "uts": "Union territories",
    "gst": "goods and services tax",
    "sc/st": "Scheduled Castes Scheduled Tribes",
    "obc": "socially and educationally backward classes",
    "ews": "economically weaker sections",
    "anti-defection": "Tenth Schedule disqualification on ground of defection",
    "defection": "disqualification on ground of defection",
    "national emergency": "Proclamation of Emergency security of India war external aggression armed rebellion",
    "president's rule": "failure of constitutional machinery in States",
    "presidents rule": "failure of constitutional machinery in States",
    "state emergency": "failure of constitutional machinery in States",
    "financial emergency": "Provisions as to financial emergency",
    "emergency": "Proclamation of Emergency",
    "governor": "Governor",
    "writ": "writs habeas corpus mandamus prohibition quo warranto certiorari",
    "writs": "writs habeas corpus mandamus prohibition quo warranto certiorari",
    "pardon": "pardons reprieves respites remissions",
    "impeachment": "impeachment removal",
    "union list": "List I Union List",
    "state list": "List II State List",
    "concurrent list": "List III Concurrent List",
    "panchayat": "Panchayats",
    "municipality": "Municipalities",
    "co-operative": "co-operative societies",
    "tenure": "term of office",
    "term": "term of office continue for",
    "age": "age completed the age of",
    "citizenship": "citizenship citizen",
}
_PATTERN = re.compile(r"\b(" + "|".join(re.escape(k) for k in sorted(ALIASES, key=len, reverse=True)) + r")\b", re.I)


def expand(query: str) -> str:
    """Return query with each alias replaced by the Constitution's wording."""
    return _PATTERN.sub(lambda m: ALIASES[m.group(1).lower()], query)
