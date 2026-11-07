"""Typed loading and validation of config/settings.yaml.

Unknown keys are rejected (a typo such as ``rerankng`` fails loudly instead of
being ignored), and every Gemini/Groq model the pipeline can call must have a
rate-limit entry, so quota checks can never silently skip a model.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

DEFAULT_PATH = Path("config/settings.yaml")


class Strict(BaseModel):
    """Base model that forbids unknown keys."""

    model_config = ConfigDict(extra="forbid")


class Corpus(Strict):
    """Which corpus artefact to use."""

    edition: str
    database: Path
    vectors_dir: Path


class Provider(Strict):
    """An API provider and the environment variable holding its key."""

    api_key_env: str


class ModelRef(Strict):
    """A model on a provider ("local" runs on this machine: no key, no quota)."""

    provider: Literal["gemini", "groq", "local"]
    model: str


class Generator(ModelRef):
    """The answer-writing model and its fallback cascade."""

    thinking_level: Literal["low", "medium", "high"] | None = None
    temperature: float = Field(ge=0, le=2)
    max_output_tokens: int = Field(gt=0)
    fallbacks: list[ModelRef] = []


class Router(ModelRef):
    """The query-classification model."""

    temperature: float = Field(ge=0, le=2)
    max_output_tokens: int = Field(gt=0)


class Embeddings(ModelRef):
    """The embedding model."""

    dimensions: int = Field(ge=32, le=3072)
    max_input_tokens: int = Field(gt=0)
    document_task_type: str
    query_task_type: str
    batch_size: int = Field(gt=0, le=250)
    quota_counts_each_input: bool = False
    # Local models only: instruction prepended to queries (not documents), and device.
    query_instruction: str | None = None
    device: Literal["auto", "cpu", "mps", "cuda"] = "auto"


class Judge(ModelRef):
    """The evaluation judge model."""

    temperature: float = Field(ge=0, le=2)


class Models(Strict):
    """All model roles."""

    generator: Generator
    router: Router
    embeddings: Embeddings
    judge: Judge


class Fusion(Strict):
    """How keyword and dense results are combined."""

    method: Literal["rrf"]
    rrf_k: int = Field(gt=0)
    keep_top: int = Field(gt=0)


class MultiArticle(Strict):
    """Limits for questions about several provisions."""

    max_subqueries: int = Field(ge=1)
    min_slots_per_subquery: int = Field(ge=1)


class CrossReferences(Strict):
    """Following "subject to article X" references."""

    enabled: bool
    max_hops: int = Field(ge=0)
    max_added: int = Field(ge=0)


class Retrieval(Strict):
    """Retrieval settings."""

    default_config: str
    reference_lookup: bool
    aliases: bool
    bm25_top_k: int = Field(gt=0)
    dense_top_k: int = Field(gt=0)
    fusion: Fusion
    multi_article: MultiArticle
    cross_references: CrossReferences


class CrossEncoder(Strict):
    """Local cross-encoder reranker."""

    model: str
    runtime: Literal["onnx-int8", "onnx-fp32", "torch"]
    max_length: int = Field(gt=0)
    # float16 on a GPU (MPS/CUDA); CPUs always use float32.
    precision: Literal["float16", "float32"] = "float16"
    batch_size: int = Field(default=16, gt=0)


class Reranking(Strict):
    """Reranking strategy and candidate counts."""

    strategy: Literal["cross_encoder", "llm_listwise", "none"]
    cross_encoder: CrossEncoder
    llm_listwise: ModelRef
    candidates_in: int = Field(gt=0)
    top_n: int = Field(gt=0)
    top_n_single: int = Field(gt=0)
    not_in_text_threshold: float | None = None

    @model_validator(mode="after")
    def _counts(self) -> Reranking:
        """Keep at most as many results as there are candidates."""
        if self.top_n > self.candidates_in or self.top_n_single > self.top_n:
            raise ValueError("need top_n_single <= top_n <= candidates_in")
        return self


class Generation(Strict):
    """Context assembly settings."""

    context_token_budget: int = Field(gt=0)
    expand_to_parent_article: bool


class Verification(Strict):
    """Citation verification settings."""

    fuzzy_quote_repair_threshold: float = Field(gt=0, le=1)
    max_regenerations: int = Field(ge=0)
    max_repairs: int = Field(ge=0)
    time_budget_seconds: float = Field(gt=0)


class Limit(Strict):
    """Requests per minute and per day for one model (None = not yet known)."""

    rpm: int | None = Field(default=None, gt=0)
    rpd: int | None = Field(default=None, gt=0)


class RateLimits(Strict):
    """Per-provider, per-model request limits."""

    safety_margin: float = Field(gt=0, le=1)
    reset_timezone: str
    gemini: dict[str, Limit]
    groq: dict[str, Limit] = {}

    def for_model(self, provider: str, model: str) -> Limit | None:
        """Return the configured limit for a model, or None if it has no entry."""
        return getattr(self, provider, {}).get(model)

    def effective(self, provider: str, model: str) -> tuple[int | None, int | None]:
        """Return (rpm, rpd) after applying the safety margin; None where unknown."""
        limit = self.for_model(provider, model)
        if limit is None:
            return (None, None)

        def scale(v: int | None) -> int | None:
            """Apply the safety margin, keeping at least one request."""
            return None if v is None else max(1, int(v * self.safety_margin))

        return scale(limit.rpm), scale(limit.rpd)


class PerClient(Strict):
    """Per-visitor limits for the public demo."""

    requests_per_minute: int = Field(gt=0)
    requests_per_day: int = Field(gt=0)


class Serving(Strict):
    """Serving-time quota and cache settings."""

    daily_budget_share: float = Field(gt=0, le=1)
    answer_cache_size: int = Field(ge=0)
    per_client: PerClient


class Conversation(Strict):
    """Multi-turn chats: storage and follow-up rewriting."""

    database: Path = Path("data/state/conversations.sqlite")
    # The rewrite prompt includes the complete chat history; this only caps
    # pathological chats so a single prompt cannot grow without bound.
    history_char_limit: int = Field(default=200_000, gt=0)


class Settings(Strict):
    """The whole configuration file."""

    corpus: Corpus
    providers: dict[Literal["gemini", "groq"], Provider]
    models: Models
    retrieval: Retrieval
    reranking: Reranking
    generation: Generation
    verification: Verification
    rate_limits: RateLimits
    serving: Serving
    conversation: Conversation = Conversation()

    def api_models(self) -> list[ModelRef]:
        """Every provider-hosted (rate-limited) model the pipeline can call."""
        m = self.models
        refs: list[ModelRef] = [m.generator, *m.generator.fallbacks, m.router, m.embeddings, m.judge]
        if self.reranking.strategy == "llm_listwise":
            refs.append(self.reranking.llm_listwise)
        seen, out = set(), []
        for r in refs:
            if r.provider == "local":
                continue
            key = (r.provider, r.model)
            if key not in seen:
                seen.add(key)
                out.append(ModelRef(provider=r.provider, model=r.model))
        return out

    @model_validator(mode="after")
    def _every_model_has_limits(self) -> Settings:
        """Require a rate-limit entry (possibly null) for every callable model."""
        missing = [
            f"{r.provider}:{r.model}"
            for r in self.api_models()
            if self.rate_limits.for_model(r.provider, r.model) is None
        ]
        if missing:
            raise ValueError(f"rate_limits has no entry for: {', '.join(missing)}")
        return self

    def unfilled_limits(self) -> list[str]:
        """Return "provider:model rpm/rpd" entries that are still null."""
        out = []
        for r in self.api_models():
            limit = self.rate_limits.for_model(r.provider, r.model)
            blanks = [k for k in ("rpm", "rpd") if getattr(limit, k) is None]
            if blanks:
                out.append(f"{r.provider}:{r.model} ({', '.join(blanks)})")
        return out

    def missing_keys(self) -> list[str]:
        """Return environment variables for providers in use that are not set."""
        used = {r.provider for r in self.api_models()}
        return [
            p.api_key_env for name, p in self.providers.items() if name in used and not os.environ.get(p.api_key_env)
        ]


def load_dotenv(path: Path = Path(".env")) -> None:
    """Load KEY=VALUE lines from .env into os.environ without overriding existing values."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def load(path: Path = DEFAULT_PATH) -> Settings:
    """Load and validate a settings file."""
    with path.open() as fh:
        return Settings.model_validate(yaml.safe_load(fh))


@lru_cache(maxsize=1)
def settings() -> Settings:
    """Return the project settings (cached), with .env loaded."""
    load_dotenv()
    return load(DEFAULT_PATH)
