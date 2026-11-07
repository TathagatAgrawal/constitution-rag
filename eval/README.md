# Evaluation

## Gold data

`gold/dev.jsonl` holds the **development split**: questions used while building and tuning the system. `gold/dev_multiturn.jsonl` holds 8 **multi-turn** items: earlier messages (`turns`) followed by a follow-up `question` that only makes sense with that history. The locked **test split** (about 250 questions, never used for tuning) does not exist yet.

**Status: draft.** All 70 dev items were drafted by the coding assistant from the corpus and carry `"author": "assistant-draft", "needs_review": true`. They must be reviewed by a person before the numbers below are treated as results. When you review an item, check the question against the official text (the page numbers are in `constitution-rag show <id>`), then set `author` to your name and `needs_review` to `false`.

Each item records:

| Field | Meaning |
|---|---|
| `type` | one of: direct_lookup, conceptual, multi_article, amendment, schedule, omitted_pending, not_in_text, out_of_scope, legal_advice, adversarial, multi_turn |
| `turns` | multi-turn items only: earlier messages asked in order before `question` |
| `expected_behaviour` | answer, not_in_text, decline_scope, decline_advice (or clarify) |
| `gold_required` | provision ids a correct answer must rest on; retrieval recall is measured against these |
| `gold_acceptable` | other ids that are fine to cite (not required) |
| `key_facts` | short strings a correct answer must contain; each one is checked automatically to appear in the gold provisions' text or amendment history. `A \| B` accepts either alternative |
| `forbidden_facts` | strings a correct answer must not contain (adversarial items) |

`constitution-rag eval-retrieval` and `eval-answers` refuse to run if any gold id is missing from the corpus or any key fact is not supported by its gold provisions, so a typo cannot silently distort the metrics. Amendment brackets in the official text ("[armed rebellion]") are ignored when matching facts.

## Retrieval metrics

A retrieved provision is credited for a gold provision when it is the same provision, contains it (an Article retrieved for a gold clause), or lies inside it. Parts, Chapters, Schedules and Lists are never credited for something deeper. Questions with no `gold_required` (not-in-text, out-of-scope, legal advice) have no retrieval score; they are evaluated on behaviour in a later phase.

Results are saved as JSON in `results/` (git is the history) with per-question top-5 lists for error analysis.

## Retrieval results (dev split, draft, 52 scored questions)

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

## Answer-level evaluation

`uv run constitution-rag eval-answers --system full no_retrieval naive_rag` scores whole answers, not just retrieval. It spends model quota (about one `gemini-3.5-flash-lite` call per question per system); `--rescore <results.json>` recomputes metrics from saved responses with no model calls.

### Systems compared

| System | What it is |
|---|---|
| `full` | **The system the web app runs**: deterministic routing, hybrid retrieval with reranking, `gemini-3.5-flash-lite` (fallbacks: Groq `gpt-oss-120b`, `gemini-3.8-flash`), citation verification. Run through the same chat service as the web app, so multi-turn items exercise follow-up rewriting. |
| `no_retrieval` (baseline A0) | The same generator answering from its own knowledge, citing provision ids from memory. |
| `naive_rag` (baseline A1) | Embedding search only (top 5 chunks), a plain prompt, no routing, look-up, reranking or verification. It reuses this project's structure-aware chunks rather than fixed-size windows, so it is slightly stronger than textbook naive RAG and any gap to `full` is conservative. Baselines skip the 8 multi-turn items (they have no conversation memory). |

### Metrics (all deterministic)

| Metric | Meaning |
|---|---|
| Right behaviour | answered / said "not in the text" / declined / asked to clarify, as the item expects |
| Key facts | share of `key_facts` present in what the user sees (dates and amendment ordinals also match other spellings: `2010-04-01` = "1 April 2010" = "April 1, 2010"; `Eighty-sixth` = "86th") |
| Citation precision / recall | cited provisions that match a gold provision / gold provisions that were cited |
| Statements passing checks | share of statements that pass the citation verifier (for baselines: would have passed; nothing is removed from their answers) |
| Quotes exact | quotes that match the official text exactly |
| Quote words / share quoted | average quote length, and the share of the cited provision's text the quote covers (long quotes highlight nothing useful) |

### Results: 7 November 2026 (dev split, 62 single-turn + 8 multi-turn items, draft gold)

Runs: `eval-answers --system full no_retrieval naive_rag --label baseline` (files `results/2026-11-07-answers-*-baseline.json`), then, **after the prompt fixes** described in the change log below, `eval-answers --system full --label fix1` (file `results/2026-11-07-answers-full-fix1.json`). The baselines were not re-run: the prompt fixes change only the full system's answer prompt. All four runs are scored with the same (corrected) gold data.

| System | Right behaviour (95% CI) | Key facts (95% CI) | Citation precision | Citation recall | Statements passing checks | Quotes exact | Avg quote words | Share of provision quoted | p50 latency |
|---|---|---|---|---|---|---|---|---|---|
| **full**, before prompt fixes (`baseline`) | 97% (93%–100%) | 98% (95%–100%) | 93% | 95% | 99% | 100% | 23.3 | 63% | 2.8 s |
| **full**, after prompt fixes (`fix1`) | 97% (93%–100%) | 95% (88%–100%) | 91% | 95% | 99% | 100% | 10.2 | 36% | 3.4 s |
| no_retrieval (A0) | 87% (77%–95%) | 89% (81%–97%) | 98% | 87% | 88% | 64% | 21.1 | 57% | 2.4 s |
| naive_rag (A1) | 71% (60%–82%) | 78% (66%–88%) | 97% | 78% | 84% | 70% | 17.9 | 48% | 3.4 s |

Key facts by question type (generated from the results files):

| Type | n | full, before fixes | full, after fixes | no_retrieval | naive_rag |
|---|---|---|---|---|---|
| adversarial | 4 | 100% | 100% | 75% | 75% |
| amendment | 10 | 100% | 90% | 75% | 90% |
| conceptual | 14 | 100% | 100% | 100% | 93% |
| direct_lookup | 8 | 100% | 88% | 100% | 75% |
| multi_article | 6 | 83% | 83% | 100% | 58% |
| multi_turn | 8 | 100% | 100% | — | — |
| omitted_pending | 4 | 100% | 100% | 50% | 50% |
| schedule | 6 | 100% | 100% | 100% | 67% |

What this shows:

- **The full system is best on behaviour, key facts, citation recall and checks passed**, and every quote it shows matches the official text exactly (by construction: the verifier repairs or removes the rest). Its **citation precision is lower** (93% vs 97–98%): it cites more provisions per answer, and some are relevant but not in the draft gold lists. Whether that is over-citing or incomplete gold data needs the gold review.
- **Answering from memory is a strong baseline on well-known questions** (89% of key facts), as the design doc predicted: popular questions are likely memorised. It fails where retrieval matters: **stale or missing knowledge** (it does not know the 106th Amendment came into force on 16 April 2026, nor the 2026 rename to "Keralam"; it says Article 238 was "repealed" rather than omitted; it cannot say whether the 44th Amendment's change to Article 22(4) is in force), and **only 64% of its quotes match the official text**.
- **Naive RAG is the weakest**: top-5 embedding search often misses the provision (citation recall 78%), and its prompt then answers "not in the text" for questions the Constitution does answer (e.g. Article 21A, Article 32(1)).
- **Follow-ups work**: all 8 multi-turn items answered with every key fact.
- **Two weaknesses of the full system** (the target of the next change): quotes are long (23 words, 63% of the cited provision on average), and twice the model answered "not in the text" although its context contained the answer (the three kinds of emergency; which amendment inserted the Tenth Schedule).
- Baseline fallbacks: Gemini did not answer 3 (`full`), 5 (`no_retrieval`) and 8 (`naive_rag`) questions, which Groq `gpt-oss-120b` answered instead. The reasons were not recorded in this run; later runs store them per answer (`fallback_errors`).

### Effect of the prompt fixes (`fix1`)

The prompt change asked for short exact quotes (3–15 words) instead of whole sentences, used "not in the text" only when nothing in the context bears on the question, and told the model that amendment notes are the official record of amendments and dates.

- **Quotes: fixed.** Average quote length fell from **23.3 to 10.2 words**, and the share of the cited provision a quote covers from **63% to 36%**, so the highlight in the source panel now points at the words that matter. Quotes still match the official text exactly (100%).
- **"Not in the text" when the answer was there: half fixed.** "Which amendment inserted it?" (follow-up about the Tenth Schedule, dev-mt-007) is now answered correctly. "What are the three kinds of emergency?" (dev-027) still gets "not in the text".
- **Key facts: 98% → 95%, within noise** (overlapping 95% intervals; two questions). One is a genuine omission: the answer to "What does Article 368(1) say?" (dev-007) no longer mentions "constituent power". The other (dev-035, "Which amendment added the Tenth Schedule?") was answered by the **fallback model** Groq `gpt-oss-120b`, which wrongly said the text does not say; Gemini had been skipped for that question.
- **Right behaviour 97%, citation recall 95%, statements passing checks 99%: unchanged.** Citation precision 93% → 91%. Median latency rose from 2.8 s to 3.4 s.
- **Fallback chain weakness found:** in this run one Groq call failed with HTTP 413 (request too large). Groq's free plan allows 8,000 tokens per minute, and the largest prompts (up to ~6,000 tokens of context plus instructions and schema) can exceed that in a single request, so the Groq fallback fails on exactly the large-context questions. The answer then fell through to `gemini-3.8-flash`.

### Measurement corrections made before reading these results

The first scoring pass used exact phrases for key facts and so marked some correct answers wrong, mostly penalising the baselines. These were fixed and all three runs **re-scored from their saved responses (no answers changed)**:

| Item | Before | After | Why |
|---|---|---|---|
| dev-006 | "opportunities for education" | `opportunities for education \| educational opportunities` | paraphrase of the same fact |
| dev-012 | "war or external aggression or armed rebellion" | three facts: "war", "external aggression", "armed rebellion" | punctuation differences |
| dev-040 | "Sanskrit" | `twenty-two \| 22` | the question asks how many languages |
| dev-060, dev-061 | "does not exist" | `does not exist \| does not contain \| no article … \| no such article` | the old wording matched only the full system's template |
| dev-018 | "sentence of death" | `sentence of death \| sentences of death` | plural form of the same fact (found while reading the `fix1` run; all runs re-scored) |
| scoring | dates matched only "1 April 2010" | also "April 1, 2010"; non-breaking hyphens treated as hyphens | equally correct spellings |

Effect: full 93% → 98% key facts; no_retrieval 83% → 89%; naive_rag 70% → 78%. The ranking did not change.

### Change log

| Date | Change | Run label | Result |
|---|---|---|---|
| 2026-11-07 | Baseline (before prompt fixes) | `baseline` | see above |
| 2026-11-07 | Prompt: quotes must be short phrases (3–15 words); "not in the text" only when nothing in the context bears on the question; amendment notes are authoritative | `fix1` | Run after the prompt fixes: quotes 23.3 → 10.2 words (63% → 36% of the provision); key facts 98% → 95% (within noise); behaviour 97% → 97%; one of two wrong "not in the text" answers fixed. **Kept.** |
