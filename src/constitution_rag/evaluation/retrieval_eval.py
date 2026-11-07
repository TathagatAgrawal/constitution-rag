"""Run retrieval configurations over a gold split and report metrics.

Results are written as JSON under eval/results/ (git is the history) and printed
as a Markdown table broken down by question type.
"""

from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Any

from constitution_rag import store
from constitution_rag.evaluation import dataset
from constitution_rag.evaluation.metrics import bootstrap_ci, mean, ndcg_at_k, recall_at_k, reciprocal_rank
from constitution_rag.retrieval.retriever import Retriever


def evaluate(db: Path, gold: Path, config: str, dense=None, reranker=None) -> dict[str, Any]:
    """Evaluate one retrieval configuration on one gold file.

    ``dense`` is a shared DenseSearcher for embedding configurations; all
    questions are embedded in one batch first so per-query latency reflects search.
    """
    con = store.connect(db)
    items = dataset.load(gold)
    problems = dataset.validate(items, con)
    if problems:
        raise ValueError("gold set is invalid:\n" + "\n".join(problems))
    kinds = dict(con.execute("SELECT id, kind FROM provisions").fetchall())
    retriever = Retriever(con, config, dense=dense, reranker=reranker)
    if dense is not None:
        dense.prefetch([it.question for it in items])
    per_item = []
    started = time.perf_counter()
    for it in items:
        t0 = time.perf_counter()
        res = retriever.retrieve(it.question)
        ms = (time.perf_counter() - t0) * 1000
        required = it.gold_required
        per_item.append(
            {
                "id": it.id,
                "type": it.type,
                "recall@5": recall_at_k(res.provisions, required, 5, kinds),
                "recall@10": recall_at_k(res.provisions, required, 10, kinds),
                "mrr": reciprocal_rank(res.provisions, required, kinds),
                "ndcg@10": ndcg_at_k(res.provisions, required, 10, kinds),
                "top5": res.provisions[:5],
                "missing_refs": [r.note for r in res.references if not r.exists],
                "top_rerank_score": res.top_rerank_score,
                "rerank_ms": round(res.rerank_seconds * 1000, 1),
                "latency_ms": round(ms, 2),
            }
        )
    metrics = ("recall@5", "recall@10", "mrr", "ndcg@10")
    overall = {m: mean([p[m] for p in per_item]) for m in metrics}
    overall["recall@5_ci95"] = bootstrap_ci([p["recall@5"] for p in per_item])
    overall["mrr_ci95"] = bootstrap_ci([p["mrr"] for p in per_item])
    overall["scored_items"] = sum(1 for p in per_item if not math.isnan(p["recall@5"]))
    by_type: dict[str, dict[str, float]] = defaultdict(dict)
    for t in sorted({p["type"] for p in per_item}):
        rows = [p for p in per_item if p["type"] == t]
        by_type[t] = {m: mean([p[m] for p in rows]) for m in metrics} | {"n": len(rows)}
    lat = sorted(p["latency_ms"] for p in per_item)
    return {
        "config": config,
        "gold": str(gold),
        "date": date.today().isoformat(),
        "items": len(items),
        "overall": overall,
        "by_type": dict(by_type),
        "rerank_ms": _percentiles([p["rerank_ms"] for p in per_item if p["rerank_ms"]]),
        "latency_ms": {
            "p50": lat[len(lat) // 2],
            "p95": lat[int(len(lat) * 0.95) - 1],
            "total_s": time.perf_counter() - started,
        },
        "per_item": per_item,
    }


def _percentiles(values: list[float]) -> dict[str, float] | None:
    """Return p50/p95 of values, or None if empty."""
    if not values:
        return None
    v = sorted(values)
    return {"p50": v[len(v) // 2], "p95": v[max(0, int(len(v) * 0.95) - 1)]}


def _fmt(x: float) -> str:
    """Format a metric for a table."""
    return "—" if isinstance(x, float) and math.isnan(x) else f"{x:.3f}"


def markdown(results: list[dict[str, Any]]) -> str:
    """Render one or more evaluation results as comparison tables."""
    lines = [
        "| Config | Recall@5 (95% CI) | Recall@10 | MRR (95% CI) | nDCG@10 | p50 ms |",
        "|---|---|---|---|---|---|",
    ]
    for r in results:
        o = r["overall"]
        lo, hi = o["recall@5_ci95"]
        mlo, mhi = o["mrr_ci95"]
        lines.append(
            f"| {r['config']} | {_fmt(o['recall@5'])} ({_fmt(lo)}–{_fmt(hi)}) | {_fmt(o['recall@10'])} | "
            f"{_fmt(o['mrr'])} ({_fmt(mlo)}–{_fmt(mhi)}) | {_fmt(o['ndcg@10'])} | {r['latency_ms']['p50']:.1f} |"
        )
    lines += ["", "Recall@5 by question type:", "", "| Type | n | " + " | ".join(r["config"] for r in results) + " |"]
    lines.append("|---|---|" + "---|" * len(results))
    for t in results[0]["by_type"]:
        lines.append(
            f"| {t} | {results[0]['by_type'][t]['n']} | "
            + " | ".join(_fmt(r["by_type"][t]["recall@5"]) for r in results)
            + " |"
        )
    return "\n".join(lines) + "\n"


def save(result: dict[str, Any], out_dir: Path = Path("eval/results")) -> Path:
    """Write a result JSON named by date, split and config."""
    out_dir.mkdir(parents=True, exist_ok=True)
    split = Path(result["gold"]).stem
    path = out_dir / f"{result['date']}-retrieval-{split}-{result['config'].replace('+', '_')}.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    return path
