import hashlib
import io
import json
import unicodedata
import zipfile
from collections.abc import Callable
from pathlib import Path

import httpx
import pytest

from grl import data
from grl.bm25 import BM25
from grl.dense import DenseIndex, EmbeddingError, OllamaEmbedder
from grl.evaluate import bootstrap_interval, markdown_table, paired_difference, score_method
from grl.fusion import reciprocal_rank_fusion
from grl.generate import REFUSAL, OllamaChat, answer_question
from grl.graph import KeyphraseExtractor, KnowledgeGraph
from grl.metrics import mrr_at_k, ndcg_at_k, recall_at_k
from grl.search import GraphSettings, Searcher
from grl.text import tokenize
from tests.conftest import HashEmbedder


def test_metrics_perfect_and_empty() -> None:
    judged = {"a": 1, "b": 1}
    assert ndcg_at_k(["a", "b", "x"], judged, 10) == pytest.approx(1.0)
    assert ndcg_at_k(["x", "y"], judged, 10) == 0.0
    assert recall_at_k(["a", "x"], judged, 10) == 0.5
    assert mrr_at_k(["x", "b"], judged, 10) == 0.5
    assert mrr_at_k(["x"] * 3, judged, 2) == 0.0


def test_bm25_ranks_matching_document_first(dataset: data.Dataset) -> None:
    texts = {i: d.full_text for i, d in dataset.corpus.items()}
    hits = BM25(texts).search("hippocampal memory", 3)
    assert hits[0][0] == "d5"


def test_bm25_matches_word_forms_and_ignores_stop_words() -> None:
    index = BM25({"a": "The statin lowered risks.", "b": "What the doctor said."})
    assert [i for i, _ in index.search("do statins lower the risk", 5)] == ["a"]
    assert index.search("what is the", 5) == []


def test_tokenize_keeps_accented_and_greek_words_whole() -> None:
    assert tokenize("Beyoncé Müller, TNF-\u03b1") == ["beyoncé", "müller", "tnf-\u03b1"]
    decomposed = unicodedata.normalize("NFD", "Müller")
    assert tokenize(decomposed) == ["müller"]
    assert tokenize("-t-cell- snake_case") == ["t-cell", "snake", "case"]


def test_rrf_rewards_agreement() -> None:
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "a", "d"]])
    assert [i for i, _ in fused][:2] == ["a", "b"]
    weighted = reciprocal_rank_fusion([["a", "b"], ["b", "a"]], weights=[1.0, 5.0])
    assert weighted[0][0] == "b"


def test_dense_index_roundtrip(
    tmp_path: Path, dataset: data.Dataset, embedder: HashEmbedder
) -> None:
    texts = {i: d.full_text for i, d in dataset.corpus.items()}
    index = DenseIndex.build(texts, embedder)
    index.save(tmp_path)
    loaded = DenseIndex.load(tmp_path)
    best = loaded.search(embedder.embed(["spatial memory neurons"])[0], 1)
    assert best[0][0] == "d5"


def test_keyphrases_and_graph_links(dataset: data.Dataset) -> None:
    texts = {i: d.full_text for i, d in dataset.corpus.items()}
    graph = KnowledgeGraph.build(texts, KeyphraseExtractor(), min_df=2, max_df_ratio=0.9)
    assert "statin" in " ".join(graph.shared_entities("d1", "d3"))
    ranked = graph.rank({"d1": 1.0})
    assert ranked[0][0] in {"d1", "d3"}
    assert "d3" in [i for i, _ in ranked]


def test_graph_roundtrip(tmp_path: Path, dataset: data.Dataset) -> None:
    texts = {i: d.full_text for i, d in dataset.corpus.items()}
    graph = KnowledgeGraph.build(texts, KeyphraseExtractor(), min_df=2, max_df_ratio=0.9)
    graph.save(tmp_path)
    loaded = KnowledgeGraph.load(tmp_path)
    assert loaded.doc_ids == graph.doc_ids
    assert loaded.entities == graph.entities


def _searcher(dataset: data.Dataset, embedder: HashEmbedder) -> Searcher:
    texts = {i: d.full_text for i, d in dataset.corpus.items()}
    extractor = KeyphraseExtractor()
    return Searcher(
        BM25(texts),
        DenseIndex.build(texts, embedder),
        embedder,
        KnowledgeGraph.build(texts, extractor, min_df=2, max_df_ratio=0.9),
        extractor,
        settings=GraphSettings(),
    )


@pytest.mark.parametrize("method", ["bm25", "dense", "hybrid", "graph", "hybrid+graph"])
def test_every_method_finds_the_relevant_documents(
    dataset: data.Dataset,
    embedder: HashEmbedder,
    method: str,
) -> None:
    searcher = _searcher(dataset, embedder)
    ids = [h.id for h in searcher.search("statin cholesterol heart", method, 3)]  # type: ignore[arg-type]
    assert {"d1", "d3"} <= set(ids)


class _Ranking:
    def __init__(self, ids: list[str]) -> None:
        self._ids = ids

    def search(self, query: object, k: int) -> list[tuple[str, float]]:
        return [(i, 1.0) for i in self._ids[:k]]


class _ReversingWalk:
    """Ranks the seeds backwards, then two other hits and one document no search found."""

    def rank(
        self, seed_docs: dict[str, float], seed_entities: object, **options: object
    ) -> list[tuple[str, float]]:
        return [(i, 1.0) for i in [*reversed(seed_docs), "d11", "d10", "new"]]


def test_graph_inserts_new_documents_and_keeps_the_hybrid_order(embedder: HashEmbedder) -> None:
    ids = [f"d{n:02}" for n in range(12)]
    searcher = Searcher(
        _Ranking(ids),  # type: ignore[arg-type]
        _Ranking(ids),  # type: ignore[arg-type]
        embedder,
        _ReversingWalk(),  # type: ignore[arg-type]
        KeyphraseExtractor(),
        settings=GraphSettings(weight=4.0),
    )
    assert [h.id for h in searcher.search("q", "hybrid+graph", 13)] == ["new", *ids]
    searcher.settings = GraphSettings(weight=0.9)
    assert [h.id for h in searcher.search("q", "hybrid+graph", 13)] == [*ids[:7], "new", *ids[7:]]
    searcher.settings = GraphSettings(weight=0.0)
    assert [h.id for h in searcher.search("q", "hybrid+graph", 12)] == ids


def test_unknown_method_is_rejected(dataset: data.Dataset, embedder: HashEmbedder) -> None:
    with pytest.raises(ValueError, match="method"):
        _searcher(dataset, embedder).search("x", "magic", 3)  # type: ignore[arg-type]


def test_evaluation_scores_and_table(dataset: data.Dataset, embedder: HashEmbedder) -> None:
    searcher = _searcher(dataset, embedder)
    results = {
        m: score_method(
            lambda q, k, m=m: [h.id for h in searcher.search(q, m, k)],  # type: ignore[misc]
            dataset.queries,
            dataset.qrels,
        )
        for m in ("bm25", "hybrid")
    }
    assert results["bm25"].ndcg10 > 0.9
    table = markdown_table(results)
    assert "| bm25 |" in table
    assert "| hybrid |" in table


def test_bootstrap_is_deterministic_and_ordered() -> None:
    values = [0.1, 0.5, 0.9, 0.4, 0.6]
    low, high = bootstrap_interval(values)
    assert (low, high) == bootstrap_interval(values)
    assert low <= sum(values) / 5 <= high
    mean, (low_d, high_d) = paired_difference([v + 0.1 for v in values], values)
    assert mean == pytest.approx(0.1)
    assert low_d <= mean <= high_d
    with pytest.raises(ValueError):
        paired_difference([1.0], [1.0, 2.0])


def _transport(handler: Callable[[httpx.Request], httpx.Response]) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_ollama_embedder_posts_batches_and_keeps_order() -> None:
    seen: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        texts = json.loads(request.content)["input"]
        seen.append(len(texts))
        return httpx.Response(200, json={"embeddings": [[3.0, 4.0]] * len(texts)})

    vectors = OllamaEmbedder(client=_transport(handler), batch_size=2).embed(["a", "b", "c"])
    assert seen == [2, 1]
    assert vectors[0].tolist() == pytest.approx([3.0, 4.0])


def test_ollama_embedder_reports_server_errors() -> None:
    client = _transport(lambda request: httpx.Response(500))
    with pytest.raises(EmbeddingError):
        OllamaEmbedder(client=client).embed(["a"])


_DROPPED = {"error": 'Post "http://127.0.0.1:1/tokenize": EOF'}


@pytest.mark.parametrize(("failures", "waited"), [(1, [1]), (2, [1, 2])])
def test_ollama_embedder_repeats_a_request_that_lost_the_tokenizer(
    failures: int, waited: list[float]
) -> None:
    replies = iter([httpx.Response(400, json=_DROPPED)] * failures)
    good = httpx.Response(200, json={"embeddings": [[3.0, 4.0]]})
    client = _transport(lambda request: next(replies, good))
    pauses: list[float] = []

    vectors = OllamaEmbedder(client=client, sleep=pauses.append).embed(["a"])

    assert vectors[0].tolist() == pytest.approx([3.0, 4.0])
    assert pauses == waited


@pytest.mark.parametrize(
    ("status", "body", "requests"),
    [
        (400, _DROPPED, 3),
        (400, {"error": "input too long"}, 1),
        (400, {"error": 'Post "http://127.0.0.1:1/tokenize": connection refused'}, 1),
        (400, {"error": "unexpected EOF"}, 1),
        (500, _DROPPED, 1),
    ],
)
def test_ollama_embedder_gives_up_and_repeats_nothing_else(
    status: int, body: dict[str, str], requests: int
) -> None:
    seen: list[bytes] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.content)
        return httpx.Response(status, json=body)

    pauses: list[float] = []
    embedder = OllamaEmbedder(client=_transport(handler), sleep=pauses.append)
    with pytest.raises(EmbeddingError):
        embedder.embed(["a"])
    assert len(seen) == requests
    assert pauses == [1, 2][: requests - 1]  # no pause after the last attempt
    assert len(set(seen)) == 1


def _chat(reply: str) -> OllamaChat:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"message": {"content": reply}})

    return OllamaChat(client=_transport(handler))


def test_answer_with_valid_citation_is_grounded(dataset: data.Dataset) -> None:
    passages = [dataset.corpus["d1"], dataset.corpus["d3"]]
    answer = answer_question("q", passages, _chat("Statins help [2]."))
    assert answer.cited == ("d3",)
    assert answer.grounded


def test_answer_with_invented_or_missing_citation_is_not_grounded(dataset: data.Dataset) -> None:
    passages = [dataset.corpus["d1"]]
    assert not answer_question("q", passages, _chat("Claim [7].")).grounded
    assert not answer_question("q", passages, _chat("No citation.")).grounded
    assert answer_question("q", [], _chat("x")).text == REFUSAL


def test_download_rejects_a_wrong_checksum(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    transport = httpx.MockTransport(lambda request: httpx.Response(200, content=b"not the data"))
    real = httpx.Client(transport=transport)
    monkeypatch.setattr(httpx, "stream", real.stream)
    with pytest.raises(data.DataError, match="differs"):
        data.download(tmp_path / "out")
    assert not (tmp_path / "out" / "scifact.zip").exists()


def test_download_unpacks_a_matching_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as bundle:
        bundle.writestr("scifact/corpus.jsonl", "")
    body = buffer.getvalue()
    real = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, content=body)))
    monkeypatch.setattr(httpx, "stream", real.stream)
    directory = data.download(tmp_path, sha256=hashlib.sha256(body).hexdigest())
    assert (directory / "corpus.jsonl").is_file()


def test_load_reads_beir_layout(tmp_path: Path) -> None:
    root = tmp_path
    (root / "qrels").mkdir()
    (root / "corpus.jsonl").write_text(
        json.dumps({"_id": "1", "title": "T", "text": "body"}) + "\n", encoding="utf-8"
    )
    (root / "queries.jsonl").write_text(
        json.dumps({"_id": "q", "text": "question"}) + "\n", encoding="utf-8"
    )
    (root / "qrels" / "test.tsv").write_text(
        "query-id\tcorpus-id\tscore\nq\t1\t1\n", encoding="utf-8"
    )
    loaded = data.load(root)
    assert loaded.corpus["1"].full_text.startswith("T")
    assert loaded.qrels == {"q": {"1": 1}}
    with pytest.raises(data.DataError):
        data.load(tmp_path / "missing")
