"""Building the indexes once and loading them into a :class:`Searcher`."""

from pathlib import Path

from grl.bm25 import BM25
from grl.data import Dataset
from grl.dense import DenseIndex, Embedder
from grl.graph import EntityExtractor, KnowledgeGraph
from grl.search import GraphSettings, Searcher


def build_indexes(
    dataset: Dataset, embedder: Embedder, extractor: EntityExtractor, directory: Path
) -> None:
    """Embed the corpus, build the graph and write both to ``directory``."""
    texts = {doc_id: doc.full_text for doc_id, doc in dataset.corpus.items()}
    DenseIndex.build(texts, embedder).save(directory / "dense")
    KnowledgeGraph.build(texts, extractor).save(directory / "graph")


def load_searcher(
    dataset: Dataset,
    embedder: Embedder,
    extractor: EntityExtractor,
    directory: Path,
    settings: GraphSettings | None = None,
) -> Searcher:
    """Index BM25 in memory and load the saved vectors and graph."""
    texts = {doc_id: doc.full_text for doc_id, doc in dataset.corpus.items()}
    return Searcher(
        BM25(texts),
        DenseIndex.load(directory / "dense"),
        embedder,
        KnowledgeGraph.load(directory / "graph"),
        extractor,
        settings=settings,
    )
