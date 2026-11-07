# Evaluation

## Gold data

`gold/dev.jsonl` holds the **development split**: questions used while building and tuning the system. The locked **test split** (about 250 questions, never used for tuning) does not exist yet.

**Status: draft.** All 62 dev items were drafted by the coding assistant from the corpus and carry `"author": "assistant-draft", "needs_review": true`. They must be reviewed by a person before the numbers below are treated as results. When you review an item, check the question against the official text (the page numbers are in `constitution-rag show <id>`), then set `author` to your name and `needs_review` to `false`.

Each item records:

| Field | Meaning |
|---|---|
| `type` | one of: direct_lookup, conceptual, multi_article, amendment, schedule, omitted_pending, not_in_text, out_of_scope, legal_advice, adversarial |
| `expected_behaviour` | answer, not_in_text, decline_scope, decline_advice (or clarify) |
| `gold_required` | provision ids a correct answer must rest on; retrieval recall is measured against these |
| `gold_acceptable` | other ids that are fine to cite (not required) |
| `key_facts` | short strings a correct answer must contain; each one is checked automatically to appear in the gold provisions' text or amendment history |
| `forbidden_facts` | strings a correct answer must not contain (adversarial items) |

`constitution-rag eval-retrieval` refuses to run if any gold id is missing from the corpus or any key fact is not supported by its gold provisions, so a typo cannot silently distort the metrics. Amendment brackets in the official text ("[armed rebellion]") are ignored when matching facts.

## Retrieval metrics

A retrieved provision is credited for a gold provision when it is the same provision, contains it (an Article retrieved for a gold clause), or lies inside it. Parts, Chapters, Schedules and Lists are never credited for something deeper. Questions with no `gold_required` (not-in-text, out-of-scope, legal advice) have no retrieval score; they are evaluated on behaviour in a later phase.

Results are saved as JSON in `results/` (git is the history) with per-question top-5 lists for error analysis.

## Current results (dev split, draft, 52 scored questions)

Embeddings: Qwen/Qwen3-Embedding-0.6B (1,024-d, local). Keyword search: SQLite FTS5 BM25. Reranker: BAAI/bge-reranker-v2-m3 (float16), top 40 first-stage candidates re-scored.

| Config | Recall@5 (95% CI) | Recall@10 | MRR (95% CI) | nDCG@10 | Added latency |
|---|---|---|---|---|---|
| bm25 | 0.787 (0.677–0.890) | 0.880 | 0.733 (0.624–0.835) | 0.757 | <1 ms |
| lookup+bm25 | 0.897 (0.813–0.967) | 0.920 | 0.784 (0.693–0.879) | 0.815 | <1 ms |
| lookup+bm25+aliases | 0.903 (0.820–0.973) | 0.913 | 0.805 (0.716–0.898) | 0.823 | <1 ms |
| dense | 0.843 (0.750–0.930) | 0.890 | 0.765 (0.669–0.857) | 0.783 | ~20 ms (query embedding) |
| lookup+dense | 0.963 (0.910–1.000) | 0.990 | 0.871 (0.802–0.946) | 0.898 | ~20 ms |
| hybrid (lookup + BM25 + dense, RRF) | 0.937 (0.870–0.990) | 0.990 | 0.872 (0.797–0.943) | 0.891 | ~20 ms |
| lookup+dense+rerank | 0.957 (0.903–1.000) | 0.987 | 0.868 (0.791–0.939) | 0.891 | ~490 ms |
| hybrid+rerank | 0.957 (0.903–1.000) | 0.987 | 0.858 (0.781–0.935) | 0.884 | ~520 ms |

Recall@5 by question type:

| Type | n | bm25 | lookup+bm25 | +aliases | dense | lookup+dense | hybrid | lookup+dense+rerank | hybrid+rerank |
|---|---|---|---|---|---|---|---|---|---|
| adversarial | 4 | 0.500 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| amendment | 10 | 0.900 | 1.000 | 1.000 | 0.900 | 1.000 | 1.000 | 0.900 | 0.900 |
| conceptual | 14 | 0.786 | 0.786 | 0.786 | 0.929 | 0.929 | 0.857 | 1.000 | 1.000 |
| direct_lookup | 8 | 0.750 | 1.000 | 1.000 | 0.750 | 1.000 | 1.000 | 1.000 | 1.000 |
| multi_article | 6 | 0.556 | 0.639 | 0.694 | 0.694 | 0.861 | 0.806 | 0.806 | 0.806 |
| omitted_pending | 4 | 0.750 | 1.000 | 1.000 | 0.500 | 1.000 | 1.000 | 1.000 | 1.000 |
| schedule | 6 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

What this shows so far:

- Deterministic reference lookup is the largest single gain for every search method.
- Dense retrieval beats keyword search on conceptual and multi-Article questions (different wording from the text), and is worse on omitted/pending provisions, which keyword search and lookup handle.
- The reranker fixes every conceptual miss (0.93 → 1.00; e.g. "Who appoints judges of the Supreme Court?" now ranks Article 124(2) first at score 0.997) but costs one amendment question and some multi-Article recall: it keeps several clauses of one Article instead of covering all the Articles asked about (e.g. Articles 352, 356 and 360 for "three kinds of emergency").
- Overall, the top four configs are statistically indistinguishable on 52 questions. The default will be decided on the locked test split.
- Gold-data note for review: dev-038 (Bodo, Dogri, Maithili, Santhali) lists only entry 3 as required although entries 4, 10 and 18 answer it equally; the metric counts it as a miss when the reranker ranks those first.

Latency and memory (Apple-silicon Mac, measured 2026-11-07): search itself is under 1 ms; embedding a question takes ~20 ms warm (~5 s model load at start-up, ~1.1 GB GPU memory). The reranker takes ~470–500 ms for 40 candidates in float16 (1.1 GB GPU memory); in float32 it took ~1.6 s and 2.2 GB with identical rankings.
