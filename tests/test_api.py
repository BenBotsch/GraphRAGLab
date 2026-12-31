import httpx
from fastapi.testclient import TestClient

from grl.api import create_app
from grl.data import Dataset
from grl.generate import OllamaChat
from tests.conftest import HashEmbedder
from tests.test_agent import _chat
from tests.test_core import _searcher


def test_search_endpoint_and_validation(dataset: Dataset, embedder: HashEmbedder) -> None:
    client = TestClient(create_app(_searcher(dataset, embedder), dataset.corpus))
    assert client.get("/health").json()["documents"] == 5
    hits = client.get("/search", params={"q": "statin cholesterol", "k": 2}).json()
    assert hits[0]["id"] in {"d1", "d3"}
    assert client.get("/search", params={"q": "x", "method": "magic"}).status_code == 422


def test_ask_endpoint_returns_a_cited_answer(dataset: Dataset, embedder: HashEmbedder) -> None:
    chat = _chat(lambda _: {"content": "Statins lower cholesterol [1]."})
    client = TestClient(create_app(_searcher(dataset, embedder), dataset.corpus, chat))
    params: dict[str, str | int] = {"q": "statin cholesterol", "k": 2}

    top = client.get("/search", params=params).json()[0]["id"]
    body = client.get("/ask", params=params).json()

    assert body == {"text": "Statins lower cholesterol [1].", "cited": [top], "grounded": True}
    assert client.get("/ask", params={"q": "x", "method": "magic"}).status_code == 422


def test_ask_endpoint_needs_a_chat_model(dataset: Dataset, embedder: HashEmbedder) -> None:
    client = TestClient(create_app(_searcher(dataset, embedder), dataset.corpus))

    assert client.get("/ask", params={"q": "statin"}).status_code == 503


def test_a_failing_model_is_a_bad_gateway(dataset: Dataset, embedder: HashEmbedder) -> None:
    transport = httpx.MockTransport(lambda _: httpx.Response(500))
    chat = OllamaChat(client=httpx.Client(transport=transport))
    client = TestClient(create_app(_searcher(dataset, embedder), dataset.corpus, chat))

    for path in ("/ask", "/agent"):
        response = client.get(path, params={"q": "statin"})
        assert response.status_code == 502
        assert "generation with" in response.json()["detail"]
