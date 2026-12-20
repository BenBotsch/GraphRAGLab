"""Dense retrieval: embeddings from a local Ollama model and an exact cosine search."""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import httpx
import numpy as np
import numpy.typing as npt

Matrix = npt.NDArray[np.float32]


class EmbeddingError(Exception):
    """The embedding service failed or answered something unexpected."""


class Embedder(Protocol):
    """Anything that turns texts into vectors."""

    def embed(self, texts: Sequence[str]) -> Matrix:
        """One row per text."""
        ...


class OllamaEmbedder:
    """Embeddings through ``/api/embed`` of a local Ollama server."""

    def __init__(
        self,
        model: str = "bge-m3",
        *,
        url: str = "http://localhost:11434",
        batch_size: int = 32,
        max_chars: int = 2000,
        client: httpx.Client | None = None,
    ) -> None:
        """Configure the model.

        Args:
            model: Name of an embedding model pulled in Ollama.
            url: Base URL of the server.
            batch_size: Texts per request.
            max_chars: Longer texts are cut, which keeps every request within the context.
            client: An HTTP client; tests pass one with a mock transport.
        """
        self.model = model
        self._url = url.rstrip("/")
        self._batch_size = batch_size
        self._max_chars = max_chars
        self._client = client or httpx.Client(timeout=300)

    def embed(self, texts: Sequence[str]) -> Matrix:
        """Embed ``texts`` in batches; rows are in the order of ``texts``.

        Raises:
            EmbeddingError: If the server is unreachable or answers a wrong number of vectors.
        """
        rows: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            batch = [text[: self._max_chars] for text in texts[start : start + self._batch_size]]
            try:
                response = self._client.post(
                    f"{self._url}/api/embed", json={"model": self.model, "input": batch}
                )
                response.raise_for_status()
                vectors = response.json()["embeddings"]
            except (httpx.HTTPError, KeyError, ValueError) as error:
                raise EmbeddingError(f"embedding with {self.model} failed: {error!r}") from error
            if len(vectors) != len(batch):
                raise EmbeddingError(f"asked for {len(batch)} vectors, got {len(vectors)}")
            rows.extend(vectors)
        return np.asarray(rows, dtype=np.float32).reshape(len(texts), -1)


class DenseIndex:
    """Normalised document vectors with an exact inner-product search."""

    def __init__(self, ids: list[str], vectors: Matrix) -> None:
        """Keep ``vectors`` (one row per id) scaled to unit length."""
        if len(ids) != len(vectors):
            raise ValueError("one vector per id is required")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        self._ids = ids
        self._vectors: Matrix = (vectors / np.where(norms == 0, 1, norms)).astype(np.float32)

    @classmethod
    def build(cls, documents: dict[str, str], embedder: Embedder) -> "DenseIndex":
        """Embed ``documents`` (id to text)."""
        ids = list(documents)
        return cls(ids, embedder.embed([documents[doc_id] for doc_id in ids]))

    def search(self, query: Matrix, k: int) -> list[tuple[str, float]]:
        """The ``k`` documents closest to ``query`` (a single vector), best first."""
        unit = query / (np.linalg.norm(query) or 1.0)
        scores = self._vectors @ unit
        top = np.argsort(-scores, kind="stable")[:k]
        return [(self._ids[i], float(scores[i])) for i in top]

    def save(self, directory: Path) -> None:
        """Write ``vectors.npy`` and ``ids.json``."""
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "vectors.npy", self._vectors)
        (directory / "ids.json").write_text(json.dumps(self._ids), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path) -> "DenseIndex":
        """Read what :meth:`save` wrote."""
        ids = json.loads((directory / "ids.json").read_text(encoding="utf-8"))
        return cls(ids, np.load(directory / "vectors.npy"))
