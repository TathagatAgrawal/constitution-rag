"""Local embedding model (sentence-transformers), no API key or quota.

Qwen3-Embedding expects queries as "Instruct: {task}" + newline + "Query:{query}" and
documents without an instruction, with left padding; vectors are L2-normalised
so cosine similarity is a dot product.
"""

from __future__ import annotations

import numpy as np

from constitution_rag.config import Settings


class LocalEmbedder:
    """Embeds texts with a locally loaded sentence-transformers model."""

    def __init__(self, cfg: Settings) -> None:
        """Load the configured model on the configured device (downloads on first use)."""
        import torch
        from sentence_transformers import SentenceTransformer

        emb = cfg.models.embeddings
        device = emb.device
        if device == "auto":
            device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
        self.cfg = cfg
        self.model = SentenceTransformer(emb.model, device=device, processor_kwargs={"padding_side": "left"})
        self.model.max_seq_length = emb.max_input_tokens
        self.device = device

    def embed(self, texts: list[str], task_type: str) -> np.ndarray:
        """Return L2-normalised float32 embeddings, one row per text."""
        emb = self.cfg.models.embeddings
        prompt = None
        if task_type == emb.query_task_type and emb.query_instruction:
            prompt = f"Instruct: {emb.query_instruction}\nQuery:"
        vectors = self.model.encode(
            texts,
            prompt=prompt,
            batch_size=emb.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype(np.float32)
        if emb.dimensions < vectors.shape[1]:
            vectors = vectors[:, : emb.dimensions]
            vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors
