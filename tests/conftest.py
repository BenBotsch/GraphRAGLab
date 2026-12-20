"""Shared fixtures: a tiny corpus and an embedder that needs no server."""

from collections.abc import Sequence

import numpy as np
import pytest

from grl.data import Dataset, Document
from grl.text import tokenize

TOPICS = {
    "d1": ("Statins", "Statin therapy lowers cholesterol and cardiovascular mortality."),
    "d2": ("Insulin", "Insulin resistance drives type two diabetes and raises glucose."),
    "d3": ("Cholesterol", "Cholesterol lowering with statin drugs reduces heart disease risk."),
    "d4": ("Glucose", "Metformin lowers glucose in type two diabetes patients."),
    "d5": ("Neurons", "Hippocampal neurons encode spatial memory in rodents."),
}


class HashEmbedder:
    """Bag of hashed words; similar wording gives similar vectors."""

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), 64), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in tokenize(text):
                out[row, sum(map(ord, token)) % 64] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1.0, norms)


@pytest.fixture
def embedder() -> HashEmbedder:
    return HashEmbedder()


@pytest.fixture
def dataset() -> Dataset:
    corpus = {i: Document(i, t, x) for i, (t, x) in TOPICS.items()}
    queries = {"q1": "statin cholesterol heart", "q2": "diabetes glucose"}
    qrels = {"q1": {"d1": 1, "d3": 1}, "q2": {"d2": 1, "d4": 1}}
    return Dataset(corpus, queries, qrels)
