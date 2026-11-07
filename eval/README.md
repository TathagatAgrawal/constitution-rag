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

| Config | Recall@5 (95% CI) | Recall@10 | MRR (95% CI) | nDCG@10 |
|---|---|---|---|---|
| bm25 | 0.787 (0.677–0.890) | 0.880 | 0.733 (0.624–0.835) | 0.757 |
| lookup+bm25 | 0.897 (0.813–0.967) | 0.920 | 0.784 (0.693–0.879) | 0.815 |
| lookup+bm25+aliases | 0.903 (0.820–0.973) | 0.913 | 0.805 (0.716–0.898) | 0.823 |

Deterministic reference lookup is the clear win: direct-lookup, omitted/pending and adversarial questions go to 1.0 Recall@5. The alias table (everyday terms such as "Lok Sabha" mapped to "House of the People") adds a little, but with 52 questions the confidence intervals overlap, so that difference is not yet meaningful. Keyword search is weakest on conceptual and multi-Article questions that use different words from the text ("composed" vs "Composition"); dense retrieval is the next comparison.
