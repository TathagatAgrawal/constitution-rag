# Plan: a local answer model (deferred)

Status: **planned, not implemented.** Recorded on 7 November 2026 so the idea and its constraints are not lost. Nothing in the current code depends on it.

## The idea

Split the two jobs the language model does today:

| Job | Today | Planned |
|---|---|---|
| Understanding the conversation and deciding what to look up | Gemini (`gemini-3.1-flash-lite` rewrites follow-ups) | **Gemini as a one-call planner**: returns a structured plan (standalone question, which tools to run, with what arguments) |
| Writing the cited answer | Gemini (`gemini-3.5-flash-lite`) with fallbacks | **A small local model** (a 2–4B instruction-tuned open-weight model) running on the machine |

Our code executes the plan (search, look up a provision, compare provisions), the local model writes the answer, and the existing deterministic citation verifier checks it.

## Why

- **Quota:** at most one Gemini call per question (none for a chat's first message). Answers become free and unlimited.
- **Free retries:** today a failed verification costs a second Gemini call; with a local model the verify-and-regenerate loop costs nothing.
- **Privacy:** answers are written locally.
- **A training story** (this is primarily a portfolio project): the small model can be improved with fine-tuning, measured on the same evaluation sets.

## Training plan (later)

The citation verifier is an automatic, deterministic reward signal, which makes this practical without manual labelling.

1. **Baseline.** Run 2–3 candidate local models on the dev split; compare with the current Gemini answers on verified-statement rate, dropped statements, key-fact recall and latency. Pick a starting model.
2. **SFT (supervised fine-tuning).** Generate many answers with a large teacher model over synthetic and real questions; keep only answers whose every statement passes the verifier. Fine-tune the small model (LoRA) on those.
3. **Preference training (DPO, or RL from verifiable rewards).** For the same question, pair an answer that passed verification with one that failed; train the model to prefer faithful, correctly cited answers.
4. **Report** before/after numbers on the locked test split, plus latency and memory.

## Constraints to check before starting

- **Teacher-model terms (must verify).** Gemini's API terms may restrict using its outputs to develop competing models. If so, generate training data with an open-weight teacher instead, e.g. `openai/gpt-oss-120b` on Groq (Apache-2.0 weights; 1,000 requests/day on the plan limits recorded in `config/settings.yaml`).
- **Licences of candidate local models (must verify)** for current versions, e.g. small Qwen, Gemma or Llama models.
- **Quality gap.** A small model will at first produce more statements the verifier drops (more "sources only" fallbacks). That gap is what the training work is meant to close and measure.
- **Hosting.** A 2–4B model runs well on an Apple-silicon GPU; on a CPU-only free host it may take tens of seconds per answer (estimate, not measured). Quantisation (e.g. 4-bit) or a GPU host would be needed for deployment.
- **One call means planning, not looping.** A true tool-calling agent makes one model call per step. Keeping to one Gemini call means Gemini plans once and our code executes the plan; allowing a second step (look at results, then decide) would double the budget.

## How it fits the current code

- The answer generator sits behind `llm.cascade.Cascade.generate(system, prompt, schema)`. A local generator implementing the same method can be swapped in by configuration, with no change to retrieval or verification.
- The conversation graph (`conversation/graph.py`, LangGraph) already separates "understand the conversation" from "answer the standalone question", which is where the planner would go.
- Evaluation: answer-level metrics (planned) are the prerequisite for comparing models fairly.
