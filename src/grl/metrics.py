"""Ranking metrics for one query. All take the ranked ids and the judged documents."""

import math
from collections.abc import Mapping, Sequence


def ndcg_at_k(ranking: Sequence[str], judged: Mapping[str, int], k: int) -> float:
    """Normalised discounted cumulative gain with graded gains; 0 without judged documents."""
    gains = [judged.get(doc_id, 0) for doc_id in ranking[:k]]
    dcg = sum(gain / math.log2(rank + 2) for rank, gain in enumerate(gains))
    ideal = sorted(judged.values(), reverse=True)[:k]
    best = sum(gain / math.log2(rank + 2) for rank, gain in enumerate(ideal))
    return dcg / best if best else 0.0


def recall_at_k(ranking: Sequence[str], judged: Mapping[str, int], k: int) -> float:
    """Share of the judged documents found in the first ``k``."""
    if not judged:
        return 0.0
    return len(set(ranking[:k]) & set(judged)) / len(judged)


def mrr_at_k(ranking: Sequence[str], judged: Mapping[str, int], k: int) -> float:
    """Reciprocal rank of the first judged document within ``k``; 0 if there is none."""
    for rank, doc_id in enumerate(ranking[:k], start=1):
        if doc_id in judged:
            return 1.0 / rank
    return 0.0
