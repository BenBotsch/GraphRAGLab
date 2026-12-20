"""A light knowledge graph: documents linked to the entities they mention.

Nodes are documents and entities, an edge carries the tf-idf weight of the entity in the
document. Two documents are related when they share rare entities. Personalized PageRank from
the best hits of a first search spreads relevance along those links, so a document that never
uses the words of the query can still be reached through a neighbour that does.
"""

import json
import math
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Protocol

import httpx
import numpy as np
import scipy.sparse as sp

from grl.text import STOPWORDS, tokenize


class ExtractionError(Exception):
    """The language model failed or did not return a usable entity list."""


class EntityExtractor(Protocol):
    """Anything that names the entities in a text."""

    def extract(self, text: str) -> list[str]:
        """Entity names; repeats are kept, they count as term frequency."""
        ...


class KeyphraseExtractor:
    """Deterministic default: content words and pairs of adjacent content words.

    This is a term graph and not a graph of named entities; it needs no model and runs on the
    whole corpus in seconds. :class:`OllamaEntityExtractor` is the alternative.
    """

    def __init__(self, min_length: int = 4) -> None:
        """Words shorter than ``min_length`` characters are not entities."""
        self._min_length = min_length

    def extract(self, text: str) -> list[str]:
        """Unigrams and adjacent bigrams without stop words."""
        tokens = tokenize(text)
        found: list[str] = []
        for position, token in enumerate(tokens):
            if token in STOPWORDS or len(token) < self._min_length:
                continue
            found.append(token)
            following = tokens[position + 1] if position + 1 < len(tokens) else ""
            if following and following not in STOPWORDS and len(following) >= self._min_length:
                found.append(f"{token} {following}")
        return found


class OllamaEntityExtractor:
    """Entities named by a local language model, as JSON."""

    PROMPT = (
        "List the biomedical entities in the text: genes, proteins, diseases, drugs, cell "
        'types, organisms and processes. Answer with JSON only: {"entities": ["name", ...]}. '
        "Use the singular lower-case form and no more than 15 names.\n\nText:\n"
    )

    def __init__(
        self,
        model: str = "qwen3:8b",
        *,
        url: str = "http://localhost:11434",
        client: httpx.Client | None = None,
    ) -> None:
        """Configure the chat model."""
        self._model = model
        self._url = url.rstrip("/")
        self._client = client or httpx.Client(timeout=300)

    def extract(self, text: str) -> list[str]:
        """Ask the model; names are lower-cased and stripped.

        Raises:
            ExtractionError: If the call fails or the answer is not the expected JSON.
        """
        payload = {
            "model": self._model,
            "messages": [{"role": "user", "content": self.PROMPT + text[:2000]}],
            "format": "json",
            "stream": False,
            "think": False,
            "options": {"temperature": 0},
        }
        try:
            response = self._client.post(f"{self._url}/api/chat", json=payload)
            response.raise_for_status()
            names = json.loads(response.json()["message"]["content"])["entities"]
        except (httpx.HTTPError, KeyError, ValueError, TypeError) as error:
            raise ExtractionError(f"entity extraction failed: {error!r}") from error
        if not isinstance(names, list):
            raise ExtractionError("entities is not a list")
        return [name.strip().lower() for name in names if isinstance(name, str) and name.strip()]


class KnowledgeGraph:
    """Bipartite document and entity graph with a personalized PageRank."""

    def __init__(self, doc_ids: list[str], entities: list[str], weights: sp.csr_matrix) -> None:
        """Wrap a document-by-entity weight matrix."""
        self.doc_ids = doc_ids
        self.entities = entities
        self._weights = weights.tocsr()
        self._doc_index = {doc_id: i for i, doc_id in enumerate(doc_ids)}
        self._entity_index = {name: i for i, name in enumerate(entities)}
        self._transition = self._build_transition()

    @classmethod
    def build(
        cls,
        documents: dict[str, str],
        extractor: EntityExtractor,
        *,
        min_df: int = 2,
        max_df_ratio: float = 0.05,
        per_doc: int = 15,
    ) -> "KnowledgeGraph":
        """Extract entities and keep the informative ones.

        Args:
            documents: Id to text.
            extractor: Names the entities of one text.
            min_df: Entities in fewer documents link nothing and are dropped.
            max_df_ratio: Entities in a larger share of the documents are too common to relate.
            per_doc: Each document keeps its entities with the highest tf-idf only.
        """
        doc_ids = list(documents)
        counts = [Counter(extractor.extract(documents[doc_id])) for doc_id in doc_ids]
        frequency: Counter[str] = Counter()
        for count in counts:
            frequency.update(count.keys())
        total = len(doc_ids)
        limit = max(min_df, int(max_df_ratio * total))
        vocabulary = sorted(name for name, df in frequency.items() if min_df <= df <= limit)
        index = {name: i for i, name in enumerate(vocabulary)}
        rows: list[int] = []
        columns: list[int] = []
        values: list[float] = []
        for row, count in enumerate(counts):
            scored = [
                ((1 + math.log(tf)) * math.log(total / frequency[name]), name)
                for name, tf in count.items()
                if name in index
            ]
            for score, name in sorted(scored, key=lambda item: (-item[0], item[1]))[:per_doc]:
                rows.append(row)
                columns.append(index[name])
                values.append(score)
        weights = sp.csr_matrix((values, (rows, columns)), shape=(total, len(vocabulary)))
        return cls(doc_ids, vocabulary, weights)

    def _build_transition(self) -> sp.csr_matrix:
        docs, entities = self._weights.shape
        top = sp.hstack([sp.csr_matrix((docs, docs)), self._weights])
        bottom = sp.hstack([self._weights.T, sp.csr_matrix((entities, entities))])
        adjacency = sp.vstack([top, bottom]).tocsr()
        sums = np.asarray(adjacency.sum(axis=1)).ravel()
        inverse = np.divide(1.0, sums, out=np.zeros_like(sums), where=sums > 0)
        return (sp.diags(inverse) @ adjacency).tocsr()

    def rank(
        self,
        seed_docs: dict[str, float],
        seed_entities: Iterable[str] = (),
        *,
        alpha: float = 0.5,
        iterations: int = 20,
        k: int = 100,
    ) -> list[tuple[str, float]]:
        """Personalized PageRank from document and entity seeds; documents only, best first.

        Args:
            seed_docs: Starting relevance per document id, for example scores of a first search.
            seed_entities: Query entities; each gets the same share of the seed mass.
            alpha: Probability to follow an edge instead of jumping back to the seeds.
            iterations: Power-iteration steps; 20 is converged at this size.
            k: How many documents to return.
        """
        start = np.zeros(len(self.doc_ids) + len(self.entities))
        for doc_id, score in seed_docs.items():
            if doc_id in self._doc_index and score > 0:
                start[self._doc_index[doc_id]] += score
        known = [name for name in seed_entities if name in self._entity_index]
        doc_mass = start.sum()
        for name in known:
            start[len(self.doc_ids) + self._entity_index[name]] += (doc_mass or 1.0) / len(known)
        if start.sum() == 0:
            return []
        start /= start.sum()
        state = start.copy()
        walk = self._transition.T.tocsr()
        for _ in range(iterations):
            state = (1 - alpha) * start + alpha * (walk @ state)
        scores = state[: len(self.doc_ids)]
        top = np.argsort(-scores, kind="stable")[:k]
        return [(self.doc_ids[i], float(scores[i])) for i in top if scores[i] > 0]

    def entities_of(self, doc_id: str, n: int = 5) -> list[str]:
        """The ``n`` entities that weigh most in a document, for explanations."""
        row = self._weights.getrow(self._doc_index[doc_id])
        order = np.argsort(-row.data, kind="stable")[:n]
        return [self.entities[row.indices[i]] for i in order]

    def shared_entities(self, first: str, second: str, n: int = 5) -> list[str]:
        """Entities two documents have in common, heaviest first; the edge between them."""
        a = self._weights.getrow(self._doc_index[first])
        b = self._weights.getrow(self._doc_index[second])
        common = set(a.indices) & set(b.indices)
        weight = {int(i): float(a[0, i] * b[0, i]) for i in common}
        return [self.entities[i] for i in sorted(weight, key=lambda i: -weight[i])[:n]]

    def save(self, directory: Path) -> None:
        """Write ``graph.npz`` and ``graph.json``."""
        directory.mkdir(parents=True, exist_ok=True)
        sp.save_npz(directory / "graph.npz", self._weights)
        payload = {"doc_ids": self.doc_ids, "entities": self.entities}
        (directory / "graph.json").write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path) -> "KnowledgeGraph":
        """Read what :meth:`save` wrote."""
        payload = json.loads((directory / "graph.json").read_text(encoding="utf-8"))
        weights = sp.load_npz(directory / "graph.npz")
        return cls(payload["doc_ids"], payload["entities"], sp.csr_matrix(weights))
