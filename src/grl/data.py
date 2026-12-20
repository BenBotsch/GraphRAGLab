"""BEIR SciFact: a pinned download and a loader for corpus, queries and judgements."""

import hashlib
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path

import httpx

URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
# The archive is public and does not change; a different hash means a different dataset.
SHA256 = "536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165"


class DataError(Exception):
    """The dataset is missing, altered or malformed."""


@dataclass(frozen=True)
class Document:
    """One abstract of the corpus."""

    id: str
    title: str
    text: str

    @property
    def full_text(self) -> str:
        """Title and abstract as one string, the unit that is indexed."""
        return f"{self.title}. {self.text}" if self.title else self.text


@dataclass(frozen=True)
class Dataset:
    """Corpus, test queries and relevance judgements of one BEIR dataset."""

    corpus: dict[str, Document]
    queries: dict[str, str]
    qrels: dict[str, dict[str, int]]


def download(target: Path, *, url: str = URL, sha256: str = SHA256) -> Path:
    """Fetch the archive, check its hash and unpack it; returns the dataset directory.

    Raises:
        DataError: If the hash does not match. Nothing is unpacked then.
    """
    target.mkdir(parents=True, exist_ok=True)
    directory = target / "scifact"
    if (directory / "corpus.jsonl").is_file():
        return directory
    archive = target / "scifact.zip"
    digest = hashlib.sha256()
    with (
        httpx.stream("GET", url, follow_redirects=True, timeout=60) as response,
        archive.open("wb") as handle,
    ):
        response.raise_for_status()
        for chunk in response.iter_bytes():
            digest.update(chunk)
            handle.write(chunk)
    if digest.hexdigest() != sha256:
        archive.unlink()
        raise DataError(f"archive hash {digest.hexdigest()} differs from the pinned {sha256}")
    with zipfile.ZipFile(archive) as bundle:
        bundle.extractall(target)
    archive.unlink()
    return directory


def load(directory: Path, split: str = "test") -> Dataset:
    """Read corpus, queries and the judgements of ``split`` of an unpacked BEIR dataset.

    Only queries with at least one judged document are kept; the others cannot be scored.

    Raises:
        DataError: If a file is missing or a line is malformed.
    """
    try:
        corpus = {
            row["_id"]: Document(row["_id"], row.get("title", ""), row["text"])
            for row in _jsonl(directory / "corpus.jsonl")
        }
        queries = {row["_id"]: row["text"] for row in _jsonl(directory / "queries.jsonl")}
        qrels = _qrels(directory / "qrels" / f"{split}.tsv")
    except (OSError, KeyError, ValueError) as error:
        raise DataError(f"cannot read {directory}: {error!r}") from error
    queries = {query_id: text for query_id, text in queries.items() if query_id in qrels}
    return Dataset(corpus, queries, qrels)


def _jsonl(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _qrels(path: Path) -> dict[str, dict[str, int]]:
    judgements: dict[str, dict[str, int]] = {}
    with path.open(encoding="utf-8") as handle:
        next(handle)  # header: query-id, corpus-id, score
        for line in handle:
            if not line.strip():
                continue
            query_id, doc_id, score = line.rstrip("\n").split("\t")
            if int(score) > 0:
                judgements.setdefault(query_id, {})[doc_id] = int(score)
    return judgements
