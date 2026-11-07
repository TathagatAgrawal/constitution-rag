"""Dense (embedding) retrieval with a resumable, content-addressed vector cache.

Vectors are cached by SHA-256 of (task type, text) in a small SQLite file next to
the corpus, so:

- building the index is resumable: if the daily quota runs out part-way, the
  next run embeds only what is missing;
- re-running an evaluation does not spend quota on queries already embedded.

With ~2,000 chunks of 768 dimensions (~6 MB) a brute-force dot product is far
below a millisecond per query, so no approximate index is needed.
"""

from __future__ import annotations

import hashlib
import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from constitution_rag.llm.quota import QuotaExhausted


def vector_cache(cfg) -> VectorCache:
    """Open the vector cache for the configured embedding model and size."""
    emb = cfg.models.embeddings
    name = emb.model.replace("/", "__")
    return VectorCache(Path(cfg.corpus.vectors_dir) / f"{name}-{emb.dimensions}.sqlite", emb.dimensions)


def make_embedder(cfg):
    """Return the embedder for the configured provider."""
    if cfg.models.embeddings.provider == "local":
        from constitution_rag.llm.local import LocalEmbedder

        return LocalEmbedder(cfg)
    from constitution_rag.llm.gemini import GeminiClient
    from constitution_rag.llm.quota import QuotaLedger

    return GeminiClient(cfg, QuotaLedger(cfg))


class Embedder(Protocol):
    """Anything that embeds a batch of texts for a task type."""

    def embed(self, texts: list[str], task_type: str) -> np.ndarray:
        """Return one normalised row per text."""
        ...


def text_key(task_type: str, text: str) -> str:
    """Content address of a text for a task type."""
    return hashlib.sha256(f"{task_type}\x00{text}".encode()).hexdigest()


class VectorCache:
    """SQLite store of normalised float32 vectors keyed by content hash.

    The web server opens the cache at start-up on the main thread but serves
    requests on worker threads, so the connection allows cross-thread use and a
    lock serialises access (SQLite connections are not safe to share unguarded).
    """

    def __init__(self, path: Path, dims: int) -> None:
        """Open (or create) the cache."""
        path.parent.mkdir(parents=True, exist_ok=True)
        self.con = sqlite3.connect(path, check_same_thread=False)
        self.lock = threading.Lock()
        self.dims = dims
        self.con.execute("CREATE TABLE IF NOT EXISTS vectors (key TEXT PRIMARY KEY, vec BLOB NOT NULL)")

    def get_many(self, keys: list[str]) -> dict[str, np.ndarray]:
        """Return cached vectors for the keys that are present."""
        out: dict[str, np.ndarray] = {}
        with self.lock:
            for i in range(0, len(keys), 500):
                part = keys[i : i + 500]
                rows = self.con.execute(
                    f"SELECT key, vec FROM vectors WHERE key IN ({','.join('?' * len(part))})", part
                ).fetchall()
                out.update({k: np.frombuffer(v, dtype=np.float32) for k, v in rows})
        return out

    def put_many(self, items: dict[str, np.ndarray]) -> None:
        """Store vectors and commit (so progress survives interruption)."""
        rows = [(k, v.astype(np.float32).tobytes()) for k, v in items.items()]
        with self.lock:
            self.con.executemany("INSERT OR REPLACE INTO vectors VALUES (?, ?)", rows)
            self.con.commit()


@dataclass
class EmbedReport:
    """Outcome of an embedding pass."""

    total: int
    cached: int
    embedded: int
    requests: int
    stopped_for_quota: str = ""

    @property
    def complete(self) -> bool:
        """True when every text has a vector."""
        return self.cached + self.embedded == self.total


def embed_texts(
    texts: list[str], task_type: str, cache: VectorCache, embedder: Embedder | None, batch_size: int
) -> tuple[dict[str, np.ndarray], EmbedReport]:
    """Return vectors for texts (by key), embedding only cache misses in batches."""
    keys = [text_key(task_type, t) for t in texts]
    found = cache.get_many(list(dict.fromkeys(keys)))
    missing = [(k, t) for k, t in dict(zip(keys, texts, strict=True)).items() if k not in found]
    report = EmbedReport(total=len(set(keys)), cached=len(found), embedded=0, requests=0)
    if missing and embedder is None:
        report.stopped_for_quota = "no embedder available"
        return found, report
    for i in range(0, len(missing), batch_size):
        batch = missing[i : i + batch_size]
        try:
            vecs = embedder.embed([t for _, t in batch], task_type)
        except QuotaExhausted as exc:
            report.stopped_for_quota = str(exc)
            break
        report.requests += 1
        new = {k: v for (k, _), v in zip(batch, vecs, strict=True)}
        cache.put_many(new)
        found.update(new)
        report.embedded += len(new)
    return found, report


class DenseIndex:
    """In-memory matrix of chunk vectors for brute-force cosine search."""

    def __init__(self, chunk_ids: list[str], matrix: np.ndarray) -> None:
        """Hold chunk ids aligned with matrix rows."""
        self.chunk_ids = chunk_ids
        self.matrix = matrix

    @classmethod
    def load(cls, con: sqlite3.Connection, cache: VectorCache, task_type: str) -> DenseIndex:
        """Build the index from cached document vectors; fails if any chunk lacks one."""
        rows = con.execute("SELECT chunk_id, embed_text FROM chunks ORDER BY ord, chunk_id").fetchall()
        keys = [text_key(task_type, r[1]) for r in rows]
        found = cache.get_many(list(dict.fromkeys(keys)))
        missing = sum(1 for k in keys if k not in found)
        if missing:
            raise RuntimeError(f"{missing} chunks have no embedding yet; run `constitution-rag embed`")
        return cls([r[0] for r in rows], np.stack([found[k] for k in keys]))

    def search(self, query_vec: np.ndarray, k: int) -> list[tuple[str, float]]:
        """Return the top-k (chunk_id, cosine similarity) pairs."""
        scores = self.matrix @ query_vec
        top = np.argpartition(-scores, min(k, len(scores) - 1))[:k]
        top = top[np.argsort(-scores[top])]
        return [(self.chunk_ids[i], float(scores[i])) for i in top]
