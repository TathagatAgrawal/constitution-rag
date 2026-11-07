"""Deterministic citation verification.

Every statement the model writes must survive these checks before the user sees it:

1. each cited id was in the context (an id outside it is repaired to its nearest
   cited ancestor if that was in the context, otherwise the citation is dropped);
2. each quote is an exact substring of the cited provision's text (after
   normalising brackets, quotes, dashes and spacing). A near miss (>= the fuzzy
   threshold) is repaired to the exact source words; anything else is dropped;
3. words the statement puts in quotation marks appear in a cited provision;
4. numbers in the statement (ages, durations, dates, amendment numbers) appear in
   the cited provisions or their amendment history.

A statement with no surviving citation, or failing checks 3-4, is removed.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field

from constitution_rag.answer.schema import Citation, Claim, ModelAnswer, Verification
from constitution_rag.corpus import Corpus, normalise

NUMBER_WORDS = {
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "eleven": "11",
    "twelve": "12",
    "fourteen": "14",
    "fifteen": "15",
    "eighteen": "18",
    "twenty": "20",
    "twenty-one": "21",
    "twenty-four": "24",
    "twenty-five": "25",
    "thirty": "30",
    "thirty-five": "35",
    "sixty": "60",
    "sixty-five": "65",
}
_QUOTED = re.compile(r"[“\"]([^”\"]{4,})[”\"]")
_NUMBER = re.compile(r"\b\d{1,4}\b")


@dataclass
class Outcome:
    """Verified claims plus a record of what was repaired or dropped and why."""

    claims: list[Claim]
    verification: Verification
    problems: list[str] = field(default_factory=list)
    cited: list[str] = field(default_factory=list)


def _fuzzy_repair(quote: str, source: str, threshold: float) -> str | None:
    """Return the exact source span closest to quote if similar enough, else None."""
    q = normalise(quote).split()
    words = source.split()
    norm_words = [normalise(w) for w in words]
    if not q or len(norm_words) < len(q):
        return None
    best, best_span = 0.0, None
    target = " ".join(q)
    for size in {len(q) - 1, len(q), len(q) + 1} - {0}:
        for i in range(0, len(norm_words) - size + 1):
            ratio = difflib.SequenceMatcher(None, target, " ".join(norm_words[i : i + size])).ratio()
            if ratio > best:
                best, best_span = ratio, (i, i + size)
    if best >= threshold and best_span:
        span = " ".join(words[best_span[0] : best_span[1]])
        return re.sub(r"[\[\]]", "", span).strip(" ,;:.")
    return None


def _numbers(text: str) -> set[str]:
    """Return digits and number words in text, as digit strings."""
    low = text.lower()
    found = set(_NUMBER.findall(low))
    for word, digit in NUMBER_WORDS.items():
        if re.search(rf"\b{word}\b", low):
            found.add(digit)
    return found


def _resolve(pid: str, allowed: set[str], corpus: Corpus) -> tuple[str | None, bool]:
    """Map a cited id to an allowed id: exact, or its nearest ancestor in the context."""
    if pid in allowed:
        return pid, False
    if corpus.get(pid) is not None:
        for anc in reversed(corpus.ancestors(pid)):
            if anc in allowed:
                return anc, True
    parts = pid.split(":")
    for cut in range(len(parts) - 1, 1, -1):
        candidate = ":".join(parts[:cut])
        if candidate in allowed:
            return candidate, True
    return None, False


def verify(answer: ModelAnswer, allowed: set[str], corpus: Corpus, threshold: float = 0.95) -> Outcome:
    """Check every claim; return only the verified ones with a summary of what happened."""
    out_claims: list[Claim] = []
    stats = Verification(total=len(answer.claims))
    problems: list[str] = []
    cited: list[str] = []
    for n, claim in enumerate(answer.claims, 1):
        citations: list[Citation] = []
        repaired = False
        for c in claim.citations:
            pid, was_repaired = _resolve(c.provision_id.strip(), allowed, corpus)
            if pid is None:
                problems.append(f"statement {n}: cited {c.provision_id!r}, which was not in the provided provisions")
                continue
            repaired |= was_repaired
            quote = c.quote.strip().strip('“”"')
            source_text = corpus.full_text(pid)
            if quote and normalise(quote) not in normalise(source_text):
                fixed = _fuzzy_repair(quote, source_text, threshold)
                if fixed is None:
                    problems.append(f"statement {n}: quote {quote!r} is not in {pid}")
                    quote = ""
                else:
                    quote, repaired = fixed, True
            citations.append(Citation(provision_id=pid, display_ref=corpus.get(pid)["display_ref"], quote=quote))
        if not citations:
            stats.dropped += 1
            continue
        evidence = normalise(" ".join(corpus.evidence(c.provision_id) for c in citations))
        bad_quotes = [q for q in _QUOTED.findall(claim.text) if normalise(q) not in evidence]
        if bad_quotes:
            problems.append(f"statement {n}: quoted words {bad_quotes[0]!r} are not in the cited provisions")
            stats.dropped += 1
            continue
        missing_numbers = _numbers(claim.text) - _numbers(evidence)
        if missing_numbers:
            problems.append(f"statement {n}: number(s) {sorted(missing_numbers)} are not in the cited provisions")
            stats.dropped += 1
            continue
        text = claim.text.strip()
        omitted = [c for c in citations if corpus.get(c.provision_id)["status"] == "omitted"]
        if omitted and "omit" not in text.lower():
            text += f" ({omitted[0].display_ref} has since been omitted.)"
            repaired = True
        stats.verified += 1
        stats.repaired += int(repaired)
        out_claims.append(Claim(text=text, citations=citations))
        cited += [c.provision_id for c in citations if c.provision_id not in cited]
    return Outcome(out_claims, stats, problems, cited)
