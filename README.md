# constitution-rag

Citation-first question answering over the Constitution of India. The user-facing product is called **Anuchhed**: ask anything about the Constitution and get an answer where every statement cites the exact Article, clause, Schedule entry or amendment it comes from, with quotes checked against the official text.

> Independent educational project. Not legal advice. Not affiliated with the Government of India.

The full design (sources, models, architecture, retrieval, citation verification, evaluation, deployment, plan) is in [anuchhed-design-doc.md](anuchhed-design-doc.md).

## Status

| Phase | State |
|---|---|
| 1. Ingestion: official PDF → provision tree + amendment history | **Done** (this README) |
| 2. Retrieval + evaluation v0 | Next |
| 3. Answers with verified citations | Planned |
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
uv sync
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

## Known limitations (ingestion)

- The First and Fourth Schedules are two-column tables; entries are captured but the column text is interleaved (state names mixed with territory descriptions). Column-aware extraction is planned.
- Symbol notes whose note sits on a different page (2 cases) are reported as warnings.

## Repository layout

```text
src/constitution_rag/
  ingest/      sources (pinned PDF), extract (char-level), structure (tree), footnotes (events), toc, build
  refs.py      citation strings and breadcrumbs
  store.py     SQLite schema and access
  cli.py       `constitution-rag ingest | show`
tests/         unit tests + golden tests on the built corpus
data/review.json  hand-reviewed source quirks
```
