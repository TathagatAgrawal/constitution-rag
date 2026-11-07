"""Cross-encoder reranking of first-stage candidates.

A cross-encoder reads the question and one candidate together and scores how well
the candidate answers it. This is slower than comparing precomputed embeddings,
so it only reorders the first stage's top candidates (40 by default).

Scores pass through a sigmoid, giving 0-1 values that can later be calibrated
into the "the Constitution does not say this" threshold.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from constitution_rag.config import Settings


@dataclass
class RerankStats:
    """Timing of the last rerank call."""

    pairs: int = 0
    seconds: float = 0.0


class CrossEncoderReranker:
    """Scores (question, passage) pairs with a local cross-encoder."""

    def __init__(self, cfg: Settings) -> None:
        """Load the configured cross-encoder on the best available device."""
        import torch
        from sentence_transformers import CrossEncoder

        rr = cfg.reranking.cross_encoder
        if rr.runtime != "torch":
            raise NotImplementedError(f"reranker runtime {rr.runtime!r} is not implemented yet; use 'torch'")
        device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
        # Half precision halves memory and is ~3.6x faster on an Apple GPU with
        # identical rankings (measured 2026-11-07); CPUs lack fast float16 maths.
        dtype = torch.float16 if rr.precision == "float16" and device != "cpu" else torch.float32
        self.model = CrossEncoder(
            rr.model,
            device=device,
            max_length=rr.max_length,
            activation_fn=torch.nn.Sigmoid(),
            model_kwargs={"torch_dtype": dtype},
        )
        self.device = device
        self.dtype = str(dtype).removeprefix("torch.")
        self.batch_size = rr.batch_size
        self.last = RerankStats()

    def score(self, query: str, passages: list[str]) -> list[float]:
        """Return a relevance score in [0, 1] for each passage."""
        if not passages:
            return []
        started = time.perf_counter()
        scores = self.model.predict([(query, p) for p in passages], batch_size=self.batch_size, show_progress_bar=False)
        self.last = RerankStats(pairs=len(passages), seconds=time.perf_counter() - started)
        return [float(s) for s in scores]
