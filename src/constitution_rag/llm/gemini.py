"""Gemini API client wrapper with quota accounting.

Every SDK call is charged to the quota ledger before it is sent: one unit per
call, or one per text for embedding batches (the free tier counts each text). A
quota rejection (HTTP 429) is classified from the API's message: per-minute limits
wait for the delay the API asks for and retry; per-day limits mark the model
exhausted until the quota resets.
"""

from __future__ import annotations

import os
import re
import time
import warnings

import numpy as np

from constitution_rag.config import Settings
from constitution_rag.llm.quota import QuotaExhausted, QuotaLedger

PROVIDER = "gemini"


def classify_quota_error(message: str) -> tuple[str, float]:
    """Return ("per_minute" | "per_day" | "unknown", seconds to wait) for a 429 message."""
    m = re.search(r"retry in ([\d.]+)s", message)
    delay = float(m.group(1)) if m else 30.0
    low = message.lower()
    if "per day" in low or "perday" in low or "per_day" in low:
        return "per_day", delay
    if "per minute" in low or "perminute" in low or "per_minute" in low:
        return "per_minute", delay
    return "unknown", delay


class GeminiClient:
    """Thin wrapper around google-genai with ledger-controlled requests."""

    def __init__(self, cfg: Settings, ledger: QuotaLedger) -> None:
        """Create the SDK client from the API key named in the config."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            from google import genai
            from google.genai import errors, types
        key = os.environ.get(cfg.providers["gemini"].api_key_env)
        if not key:
            raise RuntimeError(f"{cfg.providers['gemini'].api_key_env} is not set (add it to .env)")
        self.cfg = cfg
        self.ledger = ledger
        self.client = genai.Client(api_key=key)
        self.types = types
        self.errors = errors

    def _call(self, model: str, fn, units: int = 1):
        """Run one SDK request under the ledger, handling quota rejections.

        ``units`` is how many requests the provider charges for the call (each
        text of an embedding batch counts on the free tier). A per-minute
        rejection waits for the delay the API asks for and retries; a per-day
        rejection marks the model exhausted until the quota resets.
        """
        for attempt in range(3):
            self.ledger.acquire(PROVIDER, model, units)
            try:
                return fn()
            except self.errors.APIError as exc:
                if exc.code != 429:
                    raise
                kind, delay = classify_quota_error(exc.message or "")
                if kind == "per_day":
                    self.ledger.mark_exhausted(PROVIDER, model)
                    raise QuotaExhausted(f"gemini:{model} daily quota exhausted: {exc.message}") from exc
                if attempt == 2:
                    raise QuotaExhausted(f"gemini:{model} still rate-limited after retries: {exc.message}") from exc
                time.sleep(delay + 1)
        raise AssertionError("unreachable")

    def embed(self, texts: list[str], task_type: str) -> np.ndarray:
        """Embed texts in one request; returns L2-normalised float32 rows.

        gemini-embedding-001 does not normalise outputs below 3,072 dimensions,
        so vectors are normalised here (cosine similarity = dot product).
        """
        emb = self.cfg.models.embeddings
        config = self.types.EmbedContentConfig(task_type=task_type, output_dimensionality=emb.dimensions)
        units = len(texts) if emb.quota_counts_each_input else 1
        result = self._call(
            emb.model, lambda: self.client.models.embed_content(model=emb.model, contents=texts, config=config), units
        )
        vectors = np.array([e.values for e in result.embeddings], dtype=np.float32)
        if vectors.shape != (len(texts), emb.dimensions):
            raise ValueError(f"expected {(len(texts), emb.dimensions)} embeddings, got {vectors.shape}")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.where(norms == 0, 1, norms)

    def generate_json(
        self,
        model: str,
        system: str,
        prompt: str,
        schema,
        temperature: float,
        max_output_tokens: int,
        thinking_level: str | None = None,
    ) -> tuple[str, dict]:
        """Generate a JSON response matching a pydantic schema; returns (text, usage)."""
        thinking = self.types.ThinkingConfig(thinking_level=thinking_level.upper()) if thinking_level else None
        config = self.types.GenerateContentConfig(
            system_instruction=system,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            response_mime_type="application/json",
            response_schema=schema,
            thinking_config=thinking,
        )
        result = self._call(
            model, lambda: self.client.models.generate_content(model=model, contents=prompt, config=config)
        )
        usage = result.usage_metadata
        return result.text or "", {
            "input_tokens": getattr(usage, "prompt_token_count", None),
            "output_tokens": getattr(usage, "candidates_token_count", None),
        }
