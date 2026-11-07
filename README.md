# constitution-rag

Citation-first question answering over the Constitution of India. The user-facing product is called **Anuchhed**: ask anything about the Constitution and get an answer where every statement cites the exact Article, clause, Schedule entry or amendment it comes from, with quotes checked against the official text.

> Independent educational project. Not legal advice. Not affiliated with the Government of India.

The full design (sources, models, architecture, retrieval, citation verification, evaluation, deployment, plan) is in [anuchhed-design-doc.md](anuchhed-design-doc.md). Pending work is tracked in [TODO.md](TODO.md); evaluation results are in [eval/README.md](eval/README.md).

## Status

| Phase | State |
|---|---|
| 1. Ingestion: official PDF → provision tree + amendment history | **Done** (this README) |
| 2. Retrieval + evaluation v0 | **Done on the draft dev set**: chunking, BM25, reference lookup, local dense embeddings, hybrid fusion, cross-encoder reranking, eight-config ablation; test split still to write |
| 3. Answers with verified citations | **Working**: answer pipeline, citation verification, web UI, multi-chat follow-ups (LangGraph); answer-level evaluation still to build |
| 4. Deployment | Not started (deliberately) |

## Source of truth

The corpus is built from the Legislative Department's edition of the Constitution **as on 10 September 2026**, which incorporates all amendments up to the **Constitution (One Hundred and Sixth Amendment) Act, 2023**, the 106th Amendment's commencement on 16 April 2026, and the Kerala (Alteration of Name) Act, 2026 ("Keralam", w.e.f. 25 August 2026). The PDF is pinned by URL and SHA-256 in [`src/constitution_rag/ingest/sources.py`](src/constitution_rag/ingest/sources.py); a changed upstream file fails the build instead of being ingested silently.

## What ingestion produces

One SQLite file, `data/build/corpus-2026-09-10.sqlite`, with:

- **3,391 provisions** in the Constitution's own hierarchy: Preamble; 22 Parts and their Chapters; 506 Articles with clauses, sub-clauses, items, provisos and Explanations; 12 Schedules with their Parts/Lists, entries, headed paragraphs and oath forms; and the three reference Appendices. Each has a stable id (`art:19:cl:1:sub:a`), a citation string (`Article 19(1)(a)`), its exact text, page numbers, and status (in force / omitted / has an enacted change not yet in force).
- **Amendment events** interpreted from all 731 footnotes and the symbol notes: action (inserted, substituted, omitted, renumbered, pending), the amending instrument (including non-amendment Acts such as state name changes), amendment number, section and w.e.f. date.
- A **validation report** (`data/build/validation-2026-09-10.md`) that checks every footnote marker has a footnote and vice versa, Articles match the table of contents, no amendment newer than the edition is cited, ids are unique, and Articles are in order. Hand-reviewed source quirks are recorded in [`data/review.json`](data/review.json) and kept as `verified=0`.

How the hard parts are handled:

- **Footnote markers** (the "2" in `2[21A. Right to education`) are lost by plain text extraction, so extraction works from per-character font sizes, judged relative to each line and page because the edition mixes 15.5, 14, 12.5 and 11pt pages.
- **Overprinted footnotes** on the 106th Amendment pages ("(date yet to be notified)" printed over "w.e.f. 16-4-2026") are recovered by removing the known stale string as an interleaved subsequence.
- **Pending changes** such as the Forty-fourth Amendment's substituted Article 22(4), enacted but never brought into force, are recorded as pending events, never mixed into the text in force.
- **Provisos and Explanations** attach to the clause or sub-clause they qualify by indentation, so "Article 22(4)(a), proviso" is distinct from Article 22(4).

## Quickstart

```bash
uv sync --extra local   # --extra local installs the embedding model runtime (PyTorch)
uv run constitution-rag ingest          # downloads + verifies the PDF, builds the corpus, validates
uv run constitution-rag show art:21A    # text, hierarchy, status and amendment history
uv run constitution-rag show "sch:7:list:II:entry:2"
uv run pytest -q
```

Example:

```text
$ uv run constitution-rag show art:2A
Article 2A — Sikkim to be associated with the Union
  Part I — THE UNION AND ITS TERRITORY > Article 2A — Sikkim to be associated with the Union
  Status: omitted   Pages: 32-32

Omitted by the Constitution (Thirty-sixth Amendment) Act, 1975, s. 5 (w.e.f. 26-4-1975).]

Amendment history:
  - [inserted] Constitution (Thirty-fifth Amendment) Act, 1974 s. 2 (1975-03-01)
  - [omitted] Constitution (Thirty-sixth Amendment) Act, 1975 s. 5 (1975-04-26)
```

## Retrieval (Phase 2, so far)

- **Chunking** follows citation units: short Articles whole, long ones per clause (provisos stay with their clause), each Schedule entry separately, plus an amendment-history chunk per unit written as sentences. 2,069 chunks, all under the embedding model's 2,048-token input limit.
- **BM25 keyword search** with SQLite FTS5 (Porter stemming, headings weighted higher), built into the same corpus file.
- **Deterministic reference lookup**: "Art. 19(1)(a)", "clause (2) of article 19", "Articles 14 to 18", "State List entry 2", "Tenth Schedule para 4", "42nd Amendment", "Part IVA" and "अनुच्छेद 21" resolve straight to provision ids; "Article 400" or "Article 21C" are reported as non-existent instead of searched for.
- **Dense retrieval** with Qwen3-Embedding-0.6B running locally (no API, no quota; 2,092 chunks embedded in ~2.5 minutes on an Apple-silicon GPU), cached by text hash, and **hybrid** fusion of keyword and dense results with reciprocal rank fusion, and optional **cross-encoder reranking** (bge-reranker-v2-m3, float16 on GPU).
- **Evaluation**: a draft 62-question dev set across 10 question types, validated against the corpus, with Recall@k, MRR, nDCG@10 and bootstrap confidence intervals. See [eval/README.md](eval/README.md) for results and the review status of the questions.

```bash
uv run constitution-rag embed                       # local embeddings (first run downloads the model)
uv run constitution-rag search "Is police a state subject?"
uv run constitution-rag eval-retrieval
```

## Answers, chats and follow-up questions (Phase 3)

`uv run constitution-rag serve` starts the API and web UI on http://127.0.0.1:8000.

- **Answer pipeline:** deterministic routing (direct look-ups, non-existent provisions, curated not-in-text concepts, clarifying questions, legal-advice requests) → hybrid retrieval with reranking → `gemini-3.5-flash-lite` structured output (Groq `gpt-oss-120b`, then `gemini-3.8-flash` as fallbacks) → a deterministic citation verifier (cited ids must have been provided, quotes must match the official text, numbers must appear in the cited provisions) with one regeneration.
- **Chats and follow-ups (LangGraph):** each chat is a LangGraph thread checkpointed in SQLite. A chat's first message goes straight to the pipeline; every follow-up is first rewritten into a standalone question by `gemini-3.1-flash-lite` (its own daily quota) using the chat's complete history, and the UI shows "Interpreted as: …". Chats belong to an anonymous ID kept in the browser (no accounts) and can be deleted. Each stored message keeps the full structured answer, so features such as exporting a report of a conversation can be added as another graph node.
- **Planned, not implemented:** a small local answer model with Gemini as a one-call planner, later fine-tuned (SFT, then preference training using the citation verifier as the reward). See [docs/plans/local-answer-model.md](docs/plans/local-answer-model.md).

## Known limitations (ingestion)

- The First and Fourth Schedules are two-column tables; entries are captured but the column text is interleaved (state names mixed with territory descriptions). Column-aware extraction is planned.
- Symbol notes whose note sits on a different page (2 cases) are reported as warnings.

## Repository layout

```text
src/constitution_rag/
  ingest/      sources (pinned PDF), extract (char-level), structure (tree), footnotes (events), toc, build
  retrieval/   chunker, lexical (BM25), refparser (exact references), aliases, retriever configs
  evaluation/  dataset validation, metrics, retrieval evaluation
  refs.py      citation strings and breadcrumbs
  store.py     SQLite schema and access
  answer/      routing, context assembly, citation verification, the answer pipeline
  conversation/ LangGraph chat graph, follow-up rewriting, chat storage
  llm/         Gemini and Groq clients, fallback cascade, quota ledger, local embedder
  api/, web/   FastAPI app and the static web UI
  cli.py       `constitution-rag ingest | show | search | eval-retrieval | embed | ask | serve | config`
tests/         unit tests + golden tests on the built corpus
eval/          gold questions and saved results
data/review.json  hand-reviewed source quirks
```
