"""The retrieval methods compared in the evaluation, behind one ``search``."""

from dataclasses import dataclass
from typing import Literal, get_args

from grl.bm25 import BM25
from grl.dense import DenseIndex, Embedder
from grl.fusion import reciprocal_rank_fusion
from grl.graph import EntityExtractor, KnowledgeGraph

Method = Literal["bm25", "dense", "hybrid", "graph", "hybrid+graph"]
METHODS: tuple[str, ...] = get_args(Method)

# How deep each retriever looks before fusion, and how many hits seed the graph walk.
_DEPTH = 100
_SEEDS = 10


@dataclass(frozen=True)
class Hit:
    """A ranked document."""

    id: str
    score: float


@dataclass(frozen=True)
class GraphSettings:
    """Parameters of the graph walk and of its share in the final fusion."""

    alpha: float = 0.5
    weight: float = 0.5


class Searcher:
    """BM25, dense search, their fusion and the graph expansion over one corpus."""

    def __init__(
        self,
        bm25: BM25,
        dense: DenseIndex,
        embedder: Embedder,
        graph: KnowledgeGraph,
        extractor: EntityExtractor,
        *,
        settings: GraphSettings | None = None,
    ) -> None:
        """Combine the indexes; the embedder must be the one that built ``dense``."""
        self._bm25 = bm25
        self._dense = dense
        self._embedder = embedder
        self._graph = graph
        self._extractor = extractor
        self.settings = settings or GraphSettings()
        self._query_vectors: dict[str, object] = {}

    @property
    def graph(self) -> KnowledgeGraph:
        """The graph, for explanations."""
        return self._graph

    def search(self, query: str, method: Method = "hybrid+graph", k: int = 10) -> list[Hit]:
        """The ``k`` best documents for ``query`` by ``method``.

        Raises:
            ValueError: If ``method`` is unknown.
        """
        if method not in METHODS:
            raise ValueError(f"unknown method {method!r}; use one of {', '.join(METHODS)}")
        if method == "bm25":
            return _hits(self._bm25.search(query, k))
        if method == "dense":
            return _hits(self._dense_search(query, k))
        hybrid = self._hybrid(query)
        if method == "hybrid":
            return _hits(hybrid[:k])
        walk = self._walk(query, hybrid)
        if method == "graph":
            return _hits(walk[:k])
        # Only documents neither search returned: the hybrid hits keep their order, and the
        # graph inserts what it reaches beyond them. With weight w the best of those lands
        # where 1 / (60 + rank) falls below w / 61: after rank 8 for 0.9, first for above 1.
        found = {doc_id for doc_id, _ in hybrid}
        expansion = [doc_id for doc_id, _ in walk if doc_id not in found]
        merged = reciprocal_rank_fusion(
            [[doc_id for doc_id, _ in hybrid], expansion],
            weights=[1.0, self.settings.weight],
        )
        return _hits(merged[:k])

    def _dense_search(self, query: str, k: int) -> list[tuple[str, float]]:
        if query not in self._query_vectors:
            self._query_vectors[query] = self._embedder.embed([query])[0]
        return self._dense.search(self._query_vectors[query], k)  # type: ignore[arg-type]

    def _hybrid(self, query: str) -> list[tuple[str, float]]:
        lexical = [doc_id for doc_id, _ in self._bm25.search(query, _DEPTH)]
        semantic = [doc_id for doc_id, _ in self._dense_search(query, _DEPTH)]
        return reciprocal_rank_fusion([lexical, semantic])

    def _walk(self, query: str, hybrid: list[tuple[str, float]]) -> list[tuple[str, float]]:
        seeds = dict(hybrid[:_SEEDS])
        entities = self._extractor.extract(query)
        return self._graph.rank(seeds, entities, alpha=self.settings.alpha, k=_DEPTH)


def _hits(pairs: list[tuple[str, float]]) -> list[Hit]:
    return [Hit(doc_id, score) for doc_id, score in pairs]
