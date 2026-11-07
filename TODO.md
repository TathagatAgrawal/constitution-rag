# TODO

Pending work for Anuchhed (`constitution-rag`), grouped by area. The design is in [anuchhed-design-doc.md](anuchhed-design-doc.md); evaluation results are in [eval/README.md](eval/README.md).

## Decisions needed (project owner)

- [ ] **Gemini's under-18 term.** The API terms bar apps "directed toward, or likely to be accessed by, people under 18"; a Constitution tutor will attract students. Options: 18+ positioning and notice, or make Groq `gpt-oss-120b` the primary generator (check Groq's terms first).
- [ ] **Copyright** of showing the bare text next to answers (Copyright Act s. 52(1)(q)(ii) requires accompanying original matter; low risk, not settled law).
- [ ] **Reviewer** for the gold questions (ideally a law student, at least for a sample).
- [ ] **Hosting:** Cloud Run with a billing account (can run the local models) or Render free tier (512 MB, cannot).

## Evaluation

- [ ] **Review the 70 draft dev items** (`eval/gold/dev.jsonl`, `eval/gold/dev_multiturn.jsonl`); all are `needs_review: true`. Known issue: dev-038 lists only Bodo (entry 3) as required although entries 4, 10 and 18 answer it equally.
- [x] Record the `fix1` run (after the prompt fixes) in `eval/README.md`.
- [ ] Write the **locked test split** (~250 questions, never used for tuning) and choose the default retrieval configuration on it.
- [ ] Validate an **LLM judge** for free-text correctness against ~100 hand-labelled answers (accept only if Cohen's kappa ≥ 0.6), from a different model family than the generator.
- [ ] **CI regression gate** on answer quality using recorded model responses (no quota in CI).
- [ ] Auto-generate a results page (`eval/RESULTS.md`) from the JSON files instead of copying tables by hand.
- [ ] Investigate why Gemini was skipped for 3–8 answers per run (reasons are now stored in `fallback_errors`).
- [ ] **Groq fallback fails on large prompts** (HTTP 413): Groq's free plan allows 8,000 tokens/minute and the largest prompts can exceed it in one request. Trim the context for Groq (fewer blocks) or reorder the fallback chain; the `fix1` run fell through to `gemini-3.8-flash` (20 requests/day) once.

## Answer quality

- [x] Shorter quotes: prompt change measured (23.3 → 10.2 words; 63% → 36% of the provision).
- [ ] Remaining wrong "not in the text": "What are the three kinds of emergency?" (dev-027) still gets it although the context covers Articles 352, 356 and 360.
- [ ] Wire in the **router model** for out-of-scope detection (today only the generator decides).
- [ ] Calibrate the **"not in the text" threshold** from reranker scores on the dev split.
- [ ] Multi-Article questions (weakest type): split into sub-questions and guarantee each its own retrieval slots.
- [ ] Follow "subject to article X" cross-references (1 hop, at most 3 added provisions).
- [ ] Citation precision is lower than the baselines (93% vs 97–98%): check whether this is over-citing or incomplete gold lists.

## App and UI

- [ ] Hover/focus preview card on citation chips (in the mockups).
- [ ] Dotted underline on verified quotes in answers (in the mockups).
- [ ] 👍 / report buttons on answers, stored with the chat message.
- [ ] Links to sub-clauses on the provision page (only clauses have anchors).
- [ ] **Per-visitor rate limits** (configured in `serving.per_client`, not enforced) and the daily-budget switch to lookup-only mode.
- [ ] Structured logging (trace id, route, retrieved ids, model, timings, verification outcome).
- [ ] Rename and search chats.

## Ingestion and corpus

- [ ] Column-aware extraction for the **First and Fourth Schedule tables** (columns are interleaved today).
- [ ] Cross-check the text against a second edition / independent transcription, provision by provision.
- [ ] Freshness monitor for a new edition or a new Constitution Amendment Act (above the 106th).
- [ ] Re-try India Code as an additional cross-check source.
- [ ] Hindi (v2): needs clean Unicode text of the authoritative Hindi version and its own gold set.

## Deployment (deferred)

- [ ] Docker image; Cloud Run (or the chosen host) with GitHub Actions deploy.
- [ ] CPU runtime for the reranker (ONNX int8) and the embedder on a GPU-less host; measure cold start.
- [ ] Secrets in the host's secret store; budget alerts.
- [ ] Privacy page review now that chats are stored server-side.

## Later features

- [ ] **Conversation report:** summarise a chat into an exportable report (Markdown/PDF), every statement through the citation verifier. Add as another node in the conversation graph; each stored message already keeps its full structured answer.
- [ ] **Local answer model + fine-tuning:** see [docs/plans/local-answer-model.md](docs/plans/local-answer-model.md) (Gemini as a one-call planner, a small local model writing answers, SFT then preference training with the citation verifier as the reward). Check Gemini's terms on training with its outputs and the candidate models' licences first.
