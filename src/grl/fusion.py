"""Reciprocal rank fusion of several rankings."""

from collections import defaultdict
from collections.abc import Sequence


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]],
    *,
    weights: Sequence[float] | None = None,
    k: int = 60,
) -> list[tuple[str, float]]:
    """Merge rankings by ``sum(weight / (k + rank))``; ties break by id.

    Scores of different retrievers are not comparable, ranks are. ``k`` damps the lead of the
    first places; 60 is the value of the original paper.

    Raises:
        ValueError: If ``weights`` does not have one entry per ranking.
    """
    if weights is not None and len(weights) != len(rankings):
        raise ValueError("one weight per ranking is required")
    scores: dict[str, float] = defaultdict(float)
    for index, ranking in enumerate(rankings):
        weight = 1.0 if weights is None else weights[index]
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] += weight / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))
