"""Command-line interface: build the corpus and browse provisions."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from constitution_rag import store
from constitution_rag.ingest.sources import PRIMARY

DEFAULT_DB = Path("data/build") / f"corpus-{PRIMARY.edition_date}.sqlite"


def cmd_ingest(args: argparse.Namespace) -> int:
    """Build the corpus database from the pinned official PDF."""
    from constitution_rag.ingest.build import build

    report = build(pdf=Path(args.pdf) if args.pdf else None, out_dir=Path(args.out))
    print(f"Database: {report['database']}")
    print(f"Provisions: {sum(report['counts'].values())}  ({report['counts'].get('article', 0)} Articles)")
    print(f"Validation: {'PASS' if report['passed'] else 'FAIL'}")
    for name, items in report["checks"].items():
        if items:
            print(f"  {name}: {len(items)} {items[:8]}")
    return 0 if report["passed"] else 1


def cmd_show(args: argparse.Namespace) -> int:
    """Print a provision with its subtree text, status and amendment history."""
    con = store.connect(Path(args.db))
    row = con.execute("SELECT * FROM provisions WHERE id = ?", (args.id,)).fetchone()
    if row is None:
        print(f"No provision with id {args.id!r}", file=sys.stderr)
        return 1
    print(f"{row['display_ref']} — {row['heading']}".rstrip(" —"))
    print(f"  {row['breadcrumb']}")
    status = row["status"] + (" (has an enacted change not yet in force)" if row["has_pending"] else "")
    print(f"  Status: {status}   Pages: {row['page_start']}-{row['page_end']}")
    print()
    print(row["full_text"])
    events = con.execute(
        """SELECT DISTINCT e.* FROM events e JOIN provision_events pe ON pe.event_id = e.id
           JOIN provisions p ON p.id = pe.provision_id
           WHERE p.id = ? OR p.id LIKE ? ORDER BY e.page, e.id""",
        (args.id, args.id + ":%"),
    ).fetchall()
    if events:
        print("\nAmendment history:")
        for e in events:
            when = e["wef"] or e["effect"]
            print(f"  - [{e['action']}] {e['instrument'] or '—'} {e['section']} ({when})")
    return 0


def _dense_for(configs: list[str], con):
    """Build a shared DenseSearcher if any config needs embeddings, else None."""
    from constitution_rag.retrieval.retriever import DENSE_CONFIGS, DenseSearcher

    if not DENSE_CONFIGS.intersection(configs):
        return None
    from constitution_rag import config

    return DenseSearcher(con, config.settings())


def _reranker_for(configs: list[str]):
    """Load the cross-encoder if any config reranks, else None."""
    from constitution_rag.retrieval.retriever import RERANK_CONFIGS

    if not RERANK_CONFIGS.intersection(configs):
        return None
    from constitution_rag import config
    from constitution_rag.retrieval.rerank import CrossEncoderReranker

    return CrossEncoderReranker(config.settings())


def cmd_search(args: argparse.Namespace) -> int:
    """Run a retrieval configuration for a query and print ranked provisions."""
    from constitution_rag.retrieval.retriever import Retriever

    con = store.connect(Path(args.db))
    retriever = Retriever(con, args.config, dense=_dense_for([args.config], con), reranker=_reranker_for([args.config]))
    res = retriever.retrieve(args.query)
    for ref in res.references:
        state = "found" if ref.exists else "NOT FOUND"
        print(f"reference {ref.mention.raw!r}: {state} {ref.id or ''} {ref.note}".rstrip())
    for rank, (pid, score) in enumerate(zip(res.provisions[: args.k], res.scores, strict=False), 1):
        row = con.execute("SELECT display_ref, heading, text FROM provisions WHERE id = ?", (pid,)).fetchone()
        label = "exact" if score == float("inf") else f"{score:.2f}"
        print(f"{rank:2}. [{label}] {row['display_ref']} — {row['heading']}  {row['text'][:90]}")
    return 0


def cmd_eval_retrieval(args: argparse.Namespace) -> int:
    """Evaluate retrieval configurations on a gold split and save results."""
    from constitution_rag.evaluation import retrieval_eval

    results = []
    dense = _dense_for(args.config, store.connect(Path(args.db)))
    reranker = _reranker_for(args.config)
    for config in args.config:
        result = retrieval_eval.evaluate(Path(args.db), Path(args.gold), config, dense, reranker)
        if result.get("rerank_ms"):
            print(f"{config}: rerank time per question p50={result['rerank_ms']['p50']:.0f} ms")
        path = retrieval_eval.save(result)
        print(f"saved {path}")
        results.append(result)
    print()
    print(retrieval_eval.markdown(results))
    return 0


def cmd_embed(args: argparse.Namespace) -> int:
    """Embed all corpus chunks with the configured model (resumable, cached by text)."""
    import time

    from constitution_rag import config
    from constitution_rag.retrieval.dense import embed_texts, make_embedder, vector_cache

    cfg = config.settings()
    emb = cfg.models.embeddings
    con = store.connect(Path(args.db))
    texts = [r[0] for r in con.execute("SELECT embed_text FROM chunks ORDER BY ord, chunk_id")]
    if args.limit:
        texts = texts[: args.limit]
    started = time.perf_counter()
    embedder = make_embedder(cfg)
    _, report = embed_texts(texts, emb.document_task_type, vector_cache(cfg), embedder, emb.batch_size)
    print(f"model: {emb.provider}:{emb.model} ({emb.dimensions}-d) on {getattr(embedder, 'device', 'API')}")
    print(f"chunks: {report.total}  already cached: {report.cached}  embedded now: {report.embedded}")
    print(f"batches: {report.requests}  time: {time.perf_counter() - started:.1f}s")
    if report.stopped_for_quota:
        print(f"stopped: {report.stopped_for_quota}\nRe-run after the quota resets to continue.")
    print("index complete" if report.complete else "index incomplete")
    return 0 if report.complete else 2


def cmd_ask(args: argparse.Namespace) -> int:
    """Answer a question end to end and print the answer with citations (or JSON)."""
    import logging

    from constitution_rag.api import app as api

    logging.basicConfig(level=logging.WARNING)
    api._load()
    res = api.state.answerer.ask(args.question)
    if args.json:
        print(res.model_dump_json(indent=2))
        return 0
    v = res.verification
    print(
        f"[{res.answer_type}] model={res.model or '-'} {res.latency_ms} ms  verified {v.verified}/{v.total}"
        f" repaired {v.repaired} dropped {v.dropped}"
    )
    if res.summary:
        print(f"\n{res.summary}\n")
    for claim in res.claims:
        cites = ", ".join(c.display_ref + (f' "{c.quote}"' if c.quote else "") for c in claim.citations)
        print(f"- {claim.text}  [{cites}]")
    for opt in res.clarify_options:
        print(f"  ? {opt.label} ({opt.display_ref})")
    if res.notice:
        print(f"\nNote: {res.notice}")
    if res.sources:
        print("\nSources: " + "; ".join(f"{s.display_ref} ({s.status_label})" for s in res.sources))
    return 0


def cmd_eval_answers(args: argparse.Namespace) -> int:
    """Evaluate whole answers for one or more systems, or rescore a saved run."""
    import logging

    from constitution_rag.evaluation import answer_eval

    logging.basicConfig(level=logging.WARNING)
    if args.rescore:
        results = [answer_eval.rescore(Path(p), Path(args.db)) for p in args.rescore]
        for r, p in zip(results, args.rescore, strict=True):
            Path(p).write_text(json.dumps(r, indent=2, default=lambda x: None) + "\n")
        print(answer_eval.markdown(results))
        return 0
    runner = answer_eval.Runner(Path(args.db))
    results = []
    for system in args.system:
        label = f"{system}{'-' + args.label if args.label else ''}"
        result = answer_eval.evaluate(Path(args.db), [Path(g) for g in args.gold], system, runner, label)
        print(f"saved {answer_eval.save(result)}")
        results.append(result)
    print()
    print(answer_eval.markdown(results))
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    """Run the API and web UI with uvicorn."""
    import uvicorn

    uvicorn.run("constitution_rag.api.app:app", host=args.host, port=args.port, log_level="info")
    return 0


def cmd_config(args: argparse.Namespace) -> int:
    """Validate the settings file and report unfilled rate limits and missing API keys."""
    from constitution_rag import config

    config.load_dotenv()
    cfg = config.load(Path(args.path))
    print(f"{args.path}: valid")
    m, rr = cfg.models, cfg.reranking
    print(f"  generator: {m.generator.model} -> " + " -> ".join(f.model for f in m.generator.fallbacks))
    print(f"  router: {m.router.model}   embeddings: {m.embeddings.model} ({m.embeddings.dimensions}-d)")
    print(f"  reranking: {rr.strategy} ({rr.cross_encoder.model}), top {rr.top_n} of {rr.candidates_in}")
    print(f"  rate limits (after {cfg.rate_limits.safety_margin:.0%} safety margin):")
    for ref in cfg.api_models():
        rpm, rpd = cfg.rate_limits.effective(ref.provider, ref.model)
        print(f"    {ref.provider}:{ref.model:28} rpm={rpm if rpm else 'NOT SET':<8} rpd={rpd if rpd else 'NOT SET'}")
    unfilled = cfg.unfilled_limits()
    missing = cfg.missing_keys()
    if unfilled:
        print("  fill in from the AI Studio rate-limit page: " + "; ".join(unfilled))
    if missing:
        print("  API keys not set (add to .env): " + ", ".join(missing))
    return 0


def main(argv: list[str] | None = None) -> int:
    """Entry point for the ``constitution-rag`` command."""
    parser = argparse.ArgumentParser(prog="constitution-rag")
    sub = parser.add_subparsers(dest="command", required=True)
    ing = sub.add_parser("ingest", help="build the corpus database from the official PDF")
    ing.add_argument("--pdf", help="path to an already-downloaded PDF (default: fetch and verify)")
    ing.add_argument("--out", default="data/build", help="output directory")
    ing.set_defaults(func=cmd_ingest)
    show = sub.add_parser("show", help="show a provision by id, e.g. art:21A or sch:7:list:II:entry:2")
    show.add_argument("id")
    show.add_argument("--db", default=str(DEFAULT_DB))
    show.set_defaults(func=cmd_show)
    srch = sub.add_parser("search", help="retrieve provisions for a question (no LLM)")
    srch.add_argument("query")
    srch.add_argument("--config", default="hybrid")
    srch.add_argument("-k", type=int, default=8)
    srch.add_argument("--db", default=str(DEFAULT_DB))
    srch.set_defaults(func=cmd_search)
    ev = sub.add_parser("eval-retrieval", help="evaluate retrieval configs on a gold split")
    ev.add_argument(
        "--config",
        nargs="+",
        default=[
            "bm25",
            "lookup+bm25",
            "lookup+bm25+aliases",
            "dense",
            "lookup+dense",
            "hybrid",
            "lookup+dense+rerank",
            "hybrid+rerank",
        ],
    )
    ev.add_argument("--gold", default="eval/gold/dev.jsonl")
    ev.add_argument("--db", default=str(DEFAULT_DB))
    ev.set_defaults(func=cmd_eval_retrieval)
    emb = sub.add_parser("embed", help="embed corpus chunks with the configured embedding model")
    emb.add_argument("--db", default=str(DEFAULT_DB))
    emb.add_argument("--limit", type=int, help="embed only the first N chunks (for a trial run)")
    emb.set_defaults(func=cmd_embed)
    ask = sub.add_parser("ask", help="answer a question with verified citations")
    ask.add_argument("question")
    ask.add_argument("--json", action="store_true", help="print the full API response")
    ask.set_defaults(func=cmd_ask)
    ea = sub.add_parser("eval-answers", help="evaluate whole answers (spends model quota unless --rescore)")
    ea.add_argument("--system", nargs="+", default=["full"], choices=["full", "no_retrieval", "naive_rag"])
    ea.add_argument("--gold", nargs="+", default=["eval/gold/dev.jsonl", "eval/gold/dev_multiturn.jsonl"])
    ea.add_argument("--label", default="", help="suffix for the results file, e.g. a change being tested")
    ea.add_argument("--rescore", nargs="+", help="recompute metrics for saved results files (no model calls)")
    ea.add_argument("--db", default=str(DEFAULT_DB))
    ea.set_defaults(func=cmd_eval_answers)
    srv = sub.add_parser("serve", help="run the web app (API + UI)")
    srv.add_argument("--host", default="127.0.0.1")
    srv.add_argument("--port", type=int, default=8000)
    srv.set_defaults(func=cmd_serve)
    cfg = sub.add_parser("config", help="validate config/settings.yaml and show unfilled rate limits")
    cfg.add_argument("--path", default="config/settings.yaml")
    cfg.set_defaults(func=cmd_config)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
