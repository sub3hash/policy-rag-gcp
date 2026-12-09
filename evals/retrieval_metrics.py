"""Ranking metrics for retrieval, at policy-file level.

`ranked` is the list of source files in retrieval order (duplicates allowed, e.g. two
chunks from one policy); `gold` is the set of files that hold the answer.
"""

from __future__ import annotations

import math
from collections.abc import Sequence


def dedupe(ranked: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    return [s for s in ranked if not (s in seen or seen.add(s))]


def hit_at_k(ranked: Sequence[str], gold: set[str], k: int) -> float:
    return float(any(s in gold for s in dedupe(ranked)[:k]))


def recall_at_k(ranked: Sequence[str], gold: set[str], k: int) -> float:
    if not gold:
        return 1.0
    return len(gold & set(dedupe(ranked)[:k])) / len(gold)


def precision_at_k(ranked: Sequence[str], gold: set[str], k: int) -> float:
    top = dedupe(ranked)[:k]
    return sum(s in gold for s in top) / len(top) if top else 0.0


def reciprocal_rank(ranked: Sequence[str], gold: set[str]) -> float:
    for i, s in enumerate(dedupe(ranked), start=1):
        if s in gold:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: Sequence[str], gold: set[str], k: int) -> float:
    top = dedupe(ranked)[:k]
    dcg = sum(1.0 / math.log2(i + 2) for i, s in enumerate(top) if s in gold)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(gold), k)))
    return dcg / ideal if ideal else 0.0
