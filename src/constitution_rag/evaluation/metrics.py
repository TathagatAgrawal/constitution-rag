"""Deterministic retrieval metrics.

A retrieved provision counts as a hit for a gold provision when it is the same
provision, contains it (an Article retrieved for a gold clause), or lies inside it
(a clause retrieved for a gold Article). Containers above the Article/entry level
(Parts, Chapters, Schedules, Lists) never count for a deeper gold, so retrieving
"Part III" is not credited for "Article 21".
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence

CONTAINERS = {"part", "chapter", "schedule", "schedule_part", "schedule_list"}


def matches(retrieved: str, gold: str, kinds: dict[str, str]) -> bool:
    """Return True if a retrieved provision id should be credited for a gold id."""
    if retrieved == gold or retrieved.startswith(gold + ":"):
        return True
    return gold.startswith(retrieved + ":") and kinds.get(retrieved) not in CONTAINERS


def recall_at_k(retrieved: Sequence[str], gold: Sequence[str], k: int, kinds: dict[str, str]) -> float:
    """Fraction of gold provisions matched within the top k."""
    if not gold:
        return math.nan
    top = retrieved[:k]
    return sum(any(matches(r, g, kinds) for r in top) for g in gold) / len(gold)


def reciprocal_rank(retrieved: Sequence[str], gold: Sequence[str], kinds: dict[str, str]) -> float:
    """1 / rank of the first retrieved item matching any gold provision (0 if none)."""
    if not gold:
        return math.nan
    for i, r in enumerate(retrieved, 1):
        if any(matches(r, g, kinds) for g in gold):
            return 1.0 / i
    return 0.0


def ndcg_at_k(retrieved: Sequence[str], gold: Sequence[str], k: int, kinds: dict[str, str]) -> float:
    """Binary-relevance nDCG@k where each gold provision can be credited once."""
    if not gold:
        return math.nan
    remaining = list(gold)
    dcg = 0.0
    for i, r in enumerate(retrieved[:k], 1):
        hit = next((g for g in remaining if matches(r, g, kinds)), None)
        if hit is not None:
            remaining.remove(hit)
            dcg += 1.0 / math.log2(i + 1)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(gold), k) + 1))
    return dcg / ideal


def mean(values: Sequence[float]) -> float:
    """Mean ignoring NaN values (NaN if none)."""
    vals = [v for v in values if not math.isnan(v)]
    return sum(vals) / len(vals) if vals else math.nan


def bootstrap_ci(
    values: Sequence[float], stat: Callable[[Sequence[float]], float] = mean, n: int = 1000, seed: int = 0
) -> tuple[float, float]:
    """95% bootstrap confidence interval of stat over values (NaN ignored)."""
    vals = [v for v in values if not math.isnan(v)]
    if not vals:
        return (math.nan, math.nan)
    rng = random.Random(seed)
    samples = sorted(stat([rng.choice(vals) for _ in vals]) for _ in range(n))
    return samples[int(0.025 * n)], samples[int(0.975 * n) - 1]
