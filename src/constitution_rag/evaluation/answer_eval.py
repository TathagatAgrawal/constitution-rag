"""Answer-level evaluation: whole answers scored deterministically against the gold sets.

Systems compared (same questions, same scoring):

- ``full``: the real system: routing, hybrid retrieval with reranking, generation,
  citation verification; run through the conversation service so multi-turn items
  exercise follow-up rewriting.
- ``no_retrieval`` (baseline A0): the same generator answers from its own knowledge
  and cites provision ids from memory.
- ``naive_rag`` (baseline A1): embedding search only (top 5 chunks), a plain prompt,
  no routing, look-up, reranking or verification. It uses this project's chunks, not
  fixed-size windows, so it is a slightly stronger baseline than textbook naive RAG.

Scoring per item (all deterministic):

- behaviour: did it answer / say "not in the text" / decline / ask to clarify as expected;
- key facts present and forbidden facts absent in what the user sees (dates and
  amendment ordinals also match their other spellings: 2010-04-01 = 1 April 2010,
  Eighty-sixth = 86th);
- citation precision and recall against the gold provisions;
- quotes: exact match with the official text, length in words, and the share of
  the cited provision's text they cover (long quotes highlight nothing useful);
- verification counts, latency and the model that answered.

Every raw response is stored in the results file, so metrics can be recomputed
(``rescore``) without calling any model again.
"""

from __future__ import annotations

import json
import math
import re
import tempfile
import time
import uuid
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from typing import Any

from constitution_rag import config, store
from constitution_rag.answer.schema import ModelAnswer
from constitution_rag.answer.verify import verify
from constitution_rag.corpus import Corpus, human_date, normalise, ordinal
from constitution_rag.evaluation import dataset
from constitution_rag.evaluation.metrics import bootstrap_ci, matches, mean
from constitution_rag.ingest.footnotes import ordinal_to_int

SYSTEMS = ("full", "no_retrieval", "naive_rag")

# What the user was shown, mapped to the gold set's expected behaviours.
BEHAVIOUR = {
    "answer": "answer",
    "lookup": "answer",
    "nonexistent": "answer",  # the correct reply to "Quote Article 400"
    "sources_only": "answer",
    "lookup_only": "answer",
    "not_in_text": "not_in_text",
    "clarify": "clarify",
    "decline_advice": "decline_advice",
    "out_of_scope": "decline_scope",
}

NO_RETRIEVAL_PROMPT = """You answer questions about the Constitution of India from your own knowledge.

Cite every claim with provision ids in this scheme: art:21A (Article 21A), art:19:cl:1:sub:a (Article 19(1)(a)),
art:22:cl:4 (Article 22(4)), sch:7:list:II:entry:2 (Seventh Schedule, List II, Entry 2), sch:10 (Tenth
Schedule), preamble. Quote exact words of the Constitution where you can, in the citation's "quote" field.
If the question is not about the Constitution of India, set answer_type to "out_of_scope". If the
Constitution does not address it, set answer_type to "not_in_text". Do not give legal advice.
Write a one- or two-sentence summary, then 1-6 short claims."""

NAIVE_RAG_PROMPT = """Answer the question about the Constitution of India using the CONTEXT passages.
Cite each claim with the id shown in square brackets before the passage you used, and quote supporting words.
If the question is not about the Constitution, set answer_type to "out_of_scope"; if the passages do not
answer it, set answer_type to "not_in_text". Write a one- or two-sentence summary, then 1-6 short claims."""


# ---------- scoring ----------


def fact_variants(fact: str) -> set[str]:
    """Return accepted spellings of a key fact (dates, amendment ordinals, small numbers).

    A fact written "A | B" accepts either alternative (e.g. "does not exist | does not contain").
    """
    if " | " in fact:
        return set().union(*(fact_variants(part.strip()) for part in fact.split(" | ")))
    out = {normalise(fact)}
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", fact):
        day, month, year = human_date(fact).split()
        out |= {
            normalise(f"{day} {month} {year}"),
            normalise(f"{month} {day}, {year}"),
            normalise(f"{month} {day} {year}"),
        }
    n = ordinal_to_int(fact)
    if n:
        out.add(normalise(ordinal(n)))
    words = {"thirty-five": "35", "twenty-four": "24", "six": "6", "fourteen": "14", "three": "3"}
    low = normalise(fact)
    for w, d in words.items():
        if w in low:
            out.add(low.replace(w, d))
    return out


def shown_text(response: dict, corpus: Corpus) -> str:
    """Everything the user sees: summary, statements, notices, and for look-ups the provision text."""
    parts = [response.get("summary", ""), response.get("notice", "")]
    parts += [c["text"] for c in response.get("claims", [])]
    parts += [o.get("label", "") for o in response.get("clarify_options", [])]
    for s in response.get("sources", []):
        parts += [s.get("display_ref", ""), s.get("status_label", "")]
        if response.get("answer_type") == "lookup" and corpus.get(s["provision_id"]):
            parts.append(corpus.full_text(s["provision_id"]))
    return normalise(" ".join(p for p in parts if p))


def cited_ids(response: dict) -> list[str]:
    """Provisions the answer cites (statement citations, else the sources shown)."""
    ids = [c["provision_id"] for claim in response.get("claims", []) for c in claim.get("citations", [])]
    if not ids:
        ids = [s["provision_id"] for s in response.get("sources", [])]
    return list(dict.fromkeys(ids))


def score_item(item: dataset.Item, response: dict, corpus: Corpus, kinds: dict[str, str]) -> dict[str, Any]:
    """Score one response against its gold item."""
    behaviour = BEHAVIOUR.get(response.get("answer_type", ""), "answer")
    text = shown_text(response, corpus)
    facts = [any(v in text for v in fact_variants(f)) for f in item.key_facts]
    forbidden = [normalise(f) in text for f in item.forbidden_facts]
    cited = cited_ids(response)
    gold = item.gold_required + item.gold_acceptable
    known = [c for c in cited if c in kinds]
    precision = (
        (sum(any(matches(c, g, kinds) for g in gold) for c in known) / len(known)) if (known and gold) else math.nan
    )
    recall = (
        sum(any(matches(c, g, kinds) for c in known) for g in item.gold_required) / len(item.gold_required)
        if item.gold_required
        else math.nan
    )
    quotes = [c for claim in response.get("claims", []) for c in claim.get("citations", []) if c.get("quote")]
    exact, words, coverage = [], [], []
    for q in quotes:
        pid = q["provision_id"]
        if corpus.get(pid) is None:
            exact.append(False)
            continue
        source = normalise(corpus.full_text(pid))
        nq = normalise(q["quote"])
        exact.append(nq in source)
        words.append(len(q["quote"].split()))
        coverage.append(min(1.0, len(nq) / max(1, len(source))))
    v = response.get("verification") or {}
    return {
        "id": item.id,
        "type": item.type,
        "answer_type": response.get("answer_type", ""),
        "behaviour_ok": float(behaviour == item.expected_behaviour),
        "key_fact_recall": (sum(facts) / len(facts)) if facts else math.nan,
        "forbidden_present": float(any(forbidden)) if forbidden else math.nan,
        "citation_precision": precision,
        "citation_recall": recall,
        "invalid_citations": len(cited) - len(known),
        "quotes": len(quotes),
        "quote_exact_rate": (sum(exact) / len(exact)) if exact else math.nan,
        "quote_words": mean(words) if words else math.nan,
        "quote_coverage": mean(coverage) if coverage else math.nan,
        "claims_total": v.get("total", len(response.get("claims", []))),
        "claims_verified": v.get("verified", math.nan),
        "claims_dropped": v.get("dropped", math.nan),
        "latency_ms": response.get("latency_ms", 0),
        "model": response.get("model", ""),
    }


# ---------- systems ----------


def _baseline_response(
    output: ModelAnswer, model: str, latency_ms: int, corpus: Corpus, allowed: set[str], errors: list[str]
) -> dict:
    """Shape a baseline's raw output like an API response, with what verification would have found."""
    outcome = verify(output, allowed, corpus)
    return {
        "answer_type": {"answer": "answer", "not_in_text": "not_in_text", "out_of_scope": "out_of_scope"}[
            output.answer_type
        ],
        "summary": output.summary,
        "claims": [
            {"text": c.text, "citations": [{"provision_id": x.provision_id, "quote": x.quote} for x in c.citations]}
            for c in output.claims
        ],
        "sources": [],
        # Baselines show everything they generate; these counts say how much would have passed the checks.
        "verification": {
            "total": outcome.verification.total,
            "verified": outcome.verification.verified,
            "dropped": outcome.verification.dropped,
            "repaired": outcome.verification.repaired,
        },
        "model": model,
        "latency_ms": latency_ms,
        "fallback_errors": errors,
    }


class Runner:
    """Loads what each system needs once and answers items."""

    def __init__(self, db: Path, cfg=None) -> None:
        """Open the corpus and the shared components."""
        self.cfg = cfg or config.settings()
        self.con = store.connect(db)
        self.corpus = Corpus(self.con)
        self.kinds = dict(self.con.execute("SELECT id, kind FROM provisions").fetchall())
        self._service = None
        self._cascade = None
        self._dense = None

    def service(self):
        """Return the real system behind the conversation service, with a throwaway chat database."""
        if self._service is None:
            from constitution_rag.api import app as api
            from constitution_rag.conversation.rewrite import Rewriter
            from constitution_rag.conversation.store import ChatStore, ConversationService

            api._load()
            path = Path(tempfile.mkdtemp(prefix="eval-chats-")) / "chats.sqlite"
            self._service = ConversationService(ChatStore(path), api.state.answerer, Rewriter(self.cfg))
            self._cascade = api.state.answerer.cascade
        return self._service

    def cascade(self):
        """Return the generator cascade (shared with the full system)."""
        if self._cascade is None:
            from constitution_rag.llm.cascade import Cascade

            self._cascade = Cascade(self.cfg)
        return self._cascade

    def run_full(self, item: dataset.Item) -> dict:
        """Ask the item (with its earlier turns) through the real chat flow."""
        svc = self.service()
        user = str(uuid.uuid4())
        chat = svc.store.create(user)
        message = None
        for q in [*item.turns, item.question]:
            _, message = svc.send(user, chat.id, q)
        response = dict(message["response"])
        response["rewritten_question"] = message["standalone"] if message["rewritten"] else ""
        response["rewrite_ms"] = message.get("rewrite_ms", 0)
        return response

    def run_no_retrieval(self, item: dataset.Item) -> dict:
        """Baseline A0: answer from the model's own knowledge."""
        started = time.perf_counter()
        gen = self.cascade().generate(NO_RETRIEVAL_PROMPT, f"<question>{item.question}</question>", ModelAnswer)
        ms = int((time.perf_counter() - started) * 1000)
        return _baseline_response(gen.output, gen.model, ms, self.corpus, set(self.kinds), gen.errors)

    def run_naive_rag(self, item: dataset.Item) -> dict:
        """Baseline A1: top-5 embedding search, plain prompt, no verification."""
        from constitution_rag.retrieval.retriever import DenseSearcher

        if self._dense is None:
            self._dense = DenseSearcher(self.con, self.cfg)
        started = time.perf_counter()
        hits = self._dense.search(item.question, 5)
        rows = {
            r[0]: r
            for r in self.con.execute(
                "SELECT chunk_id, provision_id, display_ref, text FROM chunks "
                f"WHERE chunk_id IN ({','.join('?' * len(hits))})",
                [c for c, _ in hits],
            )
        }
        blocks = [f"[{rows[c][1]}] {rows[c][2]}\n{rows[c][3]}" for c, _ in hits if c in rows]
        prompt = "CONTEXT:\n" + "\n\n".join(blocks) + f"\n\n<question>{item.question}</question>"
        gen = self.cascade().generate(NAIVE_RAG_PROMPT, prompt, ModelAnswer)
        allowed: set[str] = set()
        for c, _ in hits:
            if c in rows:
                pid = rows[c][1]
                allowed |= {pid, *[k for k in self.kinds if k.startswith(pid + ":")]}
        ms = int((time.perf_counter() - started) * 1000)
        return _baseline_response(gen.output, gen.model, ms, self.corpus, allowed, gen.errors)

    def run(self, system: str, item: dataset.Item) -> dict:
        """Run one system on one item, recording failures instead of stopping the run."""
        try:
            return {"full": self.run_full, "no_retrieval": self.run_no_retrieval, "naive_rag": self.run_naive_rag}[
                system
            ](item)
        except Exception as exc:  # a quota or provider failure is a result to report, not a crash
            return {
                "answer_type": "error",
                "summary": "",
                "claims": [],
                "sources": [],
                "error": f"{type(exc).__name__}: {str(exc)[:300]}",
            }


# ---------- aggregation and reporting ----------

METRICS = (
    "behaviour_ok",
    "key_fact_recall",
    "forbidden_present",
    "citation_precision",
    "citation_recall",
    "quote_exact_rate",
    "quote_words",
    "quote_coverage",
)


def aggregate(scores: list[dict]) -> dict[str, Any]:
    """Overall and per-type means, confidence intervals, verification totals and model mix."""
    overall = {m: mean([s[m] for s in scores]) for m in METRICS}
    overall["behaviour_ok_ci95"] = bootstrap_ci([s["behaviour_ok"] for s in scores])
    overall["key_fact_recall_ci95"] = bootstrap_ci([s["key_fact_recall"] for s in scores])
    claims = sum(s["claims_total"] or 0 for s in scores)
    verified = sum(0 if math.isnan(s["claims_verified"]) else s["claims_verified"] for s in scores)
    overall["claims_total"] = claims
    overall["claims_passing_checks"] = (verified / claims) if claims else math.nan
    overall["errors"] = sum(1 for s in scores if s["answer_type"] == "error")
    lat = sorted(s["latency_ms"] for s in scores if s["latency_ms"])
    overall["latency_p50_ms"] = lat[len(lat) // 2] if lat else 0
    overall["latency_p95_ms"] = lat[max(0, int(len(lat) * 0.95) - 1)] if lat else 0
    overall["models"] = dict(Counter(s["model"] or "(no model call)" for s in scores))
    by_type: dict[str, dict] = defaultdict(dict)
    for t in sorted({s["type"] for s in scores}):
        rows = [s for s in scores if s["type"] == t]
        by_type[t] = {m: mean([s[m] for s in rows]) for m in ("behaviour_ok", "key_fact_recall", "citation_recall")}
        by_type[t]["n"] = len(rows)
    return {"overall": overall, "by_type": dict(by_type)}


def evaluate(db: Path, gold_files: list[Path], system: str, runner: Runner | None = None, label: str = "") -> dict:
    """Run one system over the gold files and return scored results with raw responses."""
    runner = runner or Runner(db)
    items = [it for f in gold_files for it in dataset.load(f)]
    problems = dataset.validate(items, runner.con)
    if problems:
        raise ValueError("gold set is invalid:\n" + "\n".join(problems))
    if system != "full":
        items = [it for it in items if not it.turns]  # baselines have no conversation memory
    records = []
    for it in items:
        response = runner.run(system, it)
        records.append(
            {"item": it.id, "response": response, "score": score_item(it, response, runner.corpus, runner.kinds)}
        )
    scores = [r["score"] for r in records]
    return {
        "system": system,
        "label": label or system,
        "gold": [str(f) for f in gold_files],
        "date": date.today().isoformat(),
        "generator": runner.cfg.models.generator.model,
        "items": len(records),
        **aggregate(scores),
        "records": records,
    }


def rescore(path: Path, db: Path) -> dict:
    """Recompute metrics from a saved results file (no model calls)."""
    result = json.loads(path.read_text())
    con = store.connect(db)
    corpus = Corpus(con)
    kinds = dict(con.execute("SELECT id, kind FROM provisions").fetchall())
    items = {it.id: it for f in result["gold"] for it in dataset.load(Path(f))}
    for r in result["records"]:
        r["score"] = score_item(items[r["item"]], r["response"], corpus, kinds)
    result.update(aggregate([r["score"] for r in result["records"]]))
    return result


def save(result: dict, out_dir: Path = Path("eval/results")) -> Path:
    """Write results (including raw responses) as JSON."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{result['date']}-answers-{result['label'].replace('+', '_')}.json"
    path.write_text(json.dumps(result, indent=2, default=lambda x: None) + "\n")
    return path


def _f(x: float, pct: bool = True) -> str:
    """Format a metric."""
    if isinstance(x, float) and math.isnan(x):
        return "—"
    return f"{x:.0%}" if pct else f"{x:.1f}"


def markdown(results: list[dict]) -> str:
    """Comparison tables for one or more systems."""
    lines = [
        "| System | Right behaviour (95% CI) | Key facts (95% CI) | Citation precision | Citation recall | "
        "Statements passing checks | Quotes exact | Avg quote words | Avg share of provision quoted | p50 latency |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        o = r["overall"]
        b_lo, b_hi = o["behaviour_ok_ci95"]
        k_lo, k_hi = o["key_fact_recall_ci95"]
        lines.append(
            f"| {r['label']} | {_f(o['behaviour_ok'])} ({_f(b_lo)}–{_f(b_hi)}) | {_f(o['key_fact_recall'])} "
            f"({_f(k_lo)}–{_f(k_hi)}) | {_f(o['citation_precision'])} | {_f(o['citation_recall'])} | "
            f"{_f(o['claims_passing_checks'])} | {_f(o['quote_exact_rate'])} | {_f(o['quote_words'], False)} | "
            f"{_f(o['quote_coverage'])} | {o['latency_p50_ms'] / 1000:.1f} s |"
        )
    lines += [
        "",
        "Key-fact recall by question type:",
        "",
        "| Type | n | " + " | ".join(r["label"] for r in results) + " |",
    ]
    lines.append("|---|---|" + "---|" * len(results))
    types = sorted({t for r in results for t in r["by_type"]})
    for t in types:
        n = max(r["by_type"].get(t, {}).get("n", 0) for r in results)
        cells = [_f(r["by_type"].get(t, {}).get("key_fact_recall", math.nan)) for r in results]
        lines.append(f"| {t} | {n} | " + " | ".join(cells) + " |")
    lines += ["", "Models used: " + "; ".join(f"{r['label']}: {r['overall']['models']}" for r in results)]
    errors = [f"{r['label']}: {r['overall']['errors']}" for r in results if r["overall"]["errors"]]
    if errors:
        lines.append("Errors (quota or provider failures): " + "; ".join(errors))
    return "\n".join(lines) + "\n"
