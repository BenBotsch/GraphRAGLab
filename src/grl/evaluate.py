"""Scores every method on the judged queries and compares them with a bootstrap."""

import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from grl.metrics import mrr_at_k, ndcg_at_k, recall_at_k

Retriever = Callable[[str, int], list[str]]

DEPTH = 100


@dataclass(frozen=True)
class Scores:
    """Mean metrics of one method plus the per-query nDCG@10 for paired comparisons."""

    ndcg10: float
    recall10: float
    recall100: float
    mrr10: float
    per_query_ndcg10: tuple[float, ...]


def score_method(
    retriever: Retriever, queries: Mapping[str, str], qrels: Mapping[str, Mapping[str, int]]
) -> Scores:
    """Run ``retriever`` for every query and average the metrics."""
    ids = sorted(queries)
    ndcg: list[float] = []
    recall10: list[float] = []
    recall100: list[float] = []
    mrr: list[float] = []
    for query_id in ids:
        ranking = retriever(queries[query_id], DEPTH)
        judged = qrels[query_id]
        ndcg.append(ndcg_at_k(ranking, judged, 10))
        recall10.append(recall_at_k(ranking, judged, 10))
        recall100.append(recall_at_k(ranking, judged, 100))
        mrr.append(mrr_at_k(ranking, judged, 10))
    return Scores(_mean(ndcg), _mean(recall10), _mean(recall100), _mean(mrr), tuple(ndcg))


def bootstrap_interval(
    values: Sequence[float], *, resamples: int = 2000, seed: int = 0
) -> tuple[float, float]:
    """95% interval of the mean by resampling the queries with a fixed seed."""
    rng = random.Random(seed)
    size = len(values)
    means = sorted(
        _mean([values[rng.randrange(size)] for _ in range(size)]) for _ in range(resamples)
    )
    return means[int(0.025 * resamples)], means[int(0.975 * resamples) - 1]


def paired_difference(
    better: Sequence[float], baseline: Sequence[float], *, resamples: int = 2000, seed: int = 0
) -> tuple[float, tuple[float, float]]:
    """Mean per-query difference and its 95% interval; the interval excluding 0 is the signal.

    Raises:
        ValueError: If the sequences differ in length.
    """
    if len(better) != len(baseline):
        raise ValueError("both methods need a score for every query")
    differences = [a - b for a, b in zip(better, baseline, strict=True)]
    return _mean(differences), bootstrap_interval(differences, resamples=resamples, seed=seed)


def markdown_table(results: Mapping[str, Scores], baseline: str = "bm25") -> str:
    """One row per method with nDCG@10 (interval), the other metrics and the gain over baseline."""
    lines = [
        "| Method | nDCG@10 (95% interval) | Recall@10 | Recall@100 | MRR@10 | "
        f"Gain in nDCG@10 over {baseline} (95% interval) |",
        "|---|---|---|---|---|---|",
    ]
    for name, scores in results.items():
        low, high = bootstrap_interval(scores.per_query_ndcg10)
        if name == baseline or baseline not in results:
            gain = "-"
        else:
            mean, (gain_low, gain_high) = paired_difference(
                scores.per_query_ndcg10, results[baseline].per_query_ndcg10
            )
            gain = f"{mean:+.3f} ({gain_low:+.3f} to {gain_high:+.3f})"
        lines.append(
            f"| {name} | {scores.ndcg10:.3f} ({low:.3f} to {high:.3f}) | {scores.recall10:.3f} | "
            f"{scores.recall100:.3f} | {scores.mrr10:.3f} | {gain} |"
        )
    return "\n".join(lines) + "\n"


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0
