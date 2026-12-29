import functools
import json
from pathlib import Path

import httpx
import pytest

from grl import cli
from grl.data import Dataset
from grl.evaluate import Scores
from grl.generate import OllamaChat
from grl.graph import ExtractionError, OllamaEntityExtractor
from tests.conftest import HashEmbedder


def _write_beir(root: Path, dataset: Dataset) -> None:
    (root / "qrels").mkdir(parents=True)
    rows = [{"_id": d.id, "title": d.title, "text": d.text} for d in dataset.corpus.values()]
    (root / "corpus.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    queries = [{"_id": q, "text": t} for q, t in dataset.queries.items()]
    (root / "queries.jsonl").write_text("\n".join(map(json.dumps, queries)), encoding="utf-8")
    lines = ["query-id\tcorpus-id\tscore"]
    lines += [f"{q}\t{d}\t{s}" for q, rel in dataset.qrels.items() for d, s in rel.items()]
    for split in ("train", "test"):
        (root / "qrels" / f"{split}.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.fixture
def workspace(tmp_path: Path, dataset: Dataset, monkeypatch: pytest.MonkeyPatch) -> Path:
    _write_beir(tmp_path / "data" / "scifact", dataset)
    monkeypatch.setattr(cli, "DATA", tmp_path / "data")
    monkeypatch.setattr(cli, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(cli, "OllamaEmbedder", lambda url: HashEmbedder())
    return tmp_path


def test_index_evaluate_and_tune(workspace: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (workspace / "results").mkdir()
    assert cli.main(["index"]) == 0
    assert cli.main(["evaluate"]) == 0
    assert "| hybrid+graph |" in capsys.readouterr().out
    metrics = json.loads((workspace / "results" / "metrics-test.json").read_text("utf-8"))
    assert set(metrics) >= {"bm25", "dense", "hybrid"}
    assert cli.main(["tune"]) == 0
    # Both searches return all five documents, so the graph adds nothing and every setting ties.
    assert "best on train: alpha=0.3 weight=0.0 " in capsys.readouterr().out


def test_tune_applies_every_setting_and_keeps_the_best(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cli.main(["index"])

    def score(retriever: functools.partial[list[str]], *_: object) -> Scores:
        settings = retriever.args[0].settings
        value = 1 - abs(settings.weight - 0.9) - abs(settings.alpha - 0.5)
        return Scores(value, 0.0, 0.0, 0.0, ())

    monkeypatch.setattr(cli, "score_method", score)
    assert cli.main(["tune"]) == 0
    assert "best on train: alpha=0.5 weight=0.9 " in capsys.readouterr().out


def test_ask_prints_a_checked_answer(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cli.main(["index"])

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"message": {"content": "Statins lower risk [1]."}})

    chat = OllamaChat(client=httpx.Client(transport=httpx.MockTransport(handler)))
    monkeypatch.setattr(cli, "OllamaChat", lambda url: chat)
    assert cli.main(["ask", "do statins help", "-k", "2"]) == 0
    assert "grounded: True" in capsys.readouterr().out


def test_missing_data_is_reported_not_raised(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "DATA", tmp_path)
    assert cli.main(["evaluate"]) == 1
    assert "error:" in capsys.readouterr().err


def _extractor(reply: str) -> OllamaEntityExtractor:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"message": {"content": reply}})

    return OllamaEntityExtractor(client=httpx.Client(transport=httpx.MockTransport(handler)))


def test_llm_extractor_normalises_names() -> None:
    names = _extractor('{"entities": [" TP53 ", "", 3, "Statin"]}').extract("text")
    assert names == ["tp53", "statin"]


@pytest.mark.parametrize("reply", ["not json", '{"entities": "x"}', '{"other": []}'])
def test_llm_extractor_rejects_malformed_answers(reply: str) -> None:
    with pytest.raises(ExtractionError):
        _extractor(reply).extract("text")
