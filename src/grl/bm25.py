"""Okapi BM25 over an inverted index."""

import math
from collections import Counter, defaultdict

from grl.text import tokenize


class BM25:
    """Lexical ranking with the usual ``k1`` and ``b`` and the non-negative idf of Lucene."""

    def __init__(self, documents: dict[str, str], *, k1: float = 1.2, b: float = 0.75) -> None:
        """Index ``documents`` (id to text)."""
        self._k1 = k1
        self._b = b
        self._postings: dict[str, list[tuple[str, int]]] = defaultdict(list)
        self._lengths: dict[str, int] = {}
        for doc_id, text in documents.items():
            tokens = tokenize(text)
            self._lengths[doc_id] = len(tokens)
            for term, count in Counter(tokens).items():
                self._postings[term].append((doc_id, count))
        self._average = sum(self._lengths.values()) / max(len(self._lengths), 1)

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        """The ``k`` best documents with their scores, best first; ties break by id."""
        scores: dict[str, float] = defaultdict(float)
        total = len(self._lengths)
        for term in set(tokenize(query)):
            postings = self._postings.get(term)
            if not postings:
                continue
            idf = math.log(1 + (total - len(postings) + 0.5) / (len(postings) + 0.5))
            for doc_id, count in postings:
                norm = 1 - self._b + self._b * self._lengths[doc_id] / self._average
                scores[doc_id] += idf * count * (self._k1 + 1) / (count + self._k1 * norm)
        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        return ranked[:k]
