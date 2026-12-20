from fastapi.testclient import TestClient

from grl.api import create_app
from grl.data import Dataset
from tests.conftest import HashEmbedder
from tests.test_core import _searcher


def test_search_endpoint_and_validation(dataset: Dataset, embedder: HashEmbedder) -> None:
    client = TestClient(create_app(_searcher(dataset, embedder), dataset.corpus))
    assert client.get("/health").json()["documents"] == 5
    hits = client.get("/search", params={"q": "statin cholesterol", "k": 2}).json()
    assert hits[0]["id"] in {"d1", "d3"}
    assert client.get("/search", params={"q": "x", "method": "magic"}).status_code == 422
