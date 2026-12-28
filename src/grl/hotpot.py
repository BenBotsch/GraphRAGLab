"""HotpotQA, the multi-hop dataset: a pinned download turned into the BEIR layout.

Every question needs two paragraphs. A seeded sample of the distractor validation set is
pooled into one corpus: its ``test`` questions are scored, its disjoint ``train`` questions
are only used to tune. The gold answers are kept beside the corpus for the answer evaluation.
"""

import hashlib
import json
import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from grl.data import DataError

REVISION = "1908d6afbbead072334abe2965f91bd2709910ab"
URL = (
    "https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/"
    f"{REVISION}/distractor/validation-00000-of-00001.parquet"
)
SHA256 = "c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6"

TEST_QUESTIONS = 500
TRAIN_QUESTIONS = 200


@dataclass(frozen=True)
class Gold:
    """What HotpotQA says about one question beyond the relevant paragraphs."""

    answer: str
    # One (paragraph id, sentence) pair per annotated supporting sentence.
    support: tuple[tuple[str, str], ...]


def download(target: Path, *, url: str = URL, sha256: str = SHA256) -> Path:
    """Fetch the parquet file, check its hash and convert it; returns the dataset directory.

    Raises:
        DataError: If the hash does not match or pyarrow is not installed.
    """
    directory = target / "hotpot"
    if (directory / "corpus.jsonl").is_file():
        return directory
    target.mkdir(parents=True, exist_ok=True)
    archive = target / "hotpot.parquet"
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
        raise DataError(f"file hash {digest.hexdigest()} differs from the pinned {sha256}")
    convert(_read_parquet(archive), directory)
    archive.unlink()
    return directory


def convert(
    rows: Sequence[dict[str, Any]],
    directory: Path,
    *,
    test: int = TEST_QUESTIONS,
    train: int = TRAIN_QUESTIONS,
    seed: int = 0,
) -> None:
    """Write corpus, queries, judgements and gold answers of a seeded sample of ``rows``.

    Raises:
        DataError: If there are fewer rows than the two splits need.
    """
    if len(rows) < test + train:
        raise DataError(f"need {test + train} questions, got {len(rows)}")
    sample = random.Random(seed).sample(list(rows), test + train)
    splits = {"test": sample[:test], "train": sample[test:]}
    corpus: dict[str, str] = {}
    queries: list[dict[str, str]] = []
    gold: list[dict[str, Any]] = []
    (directory / "qrels").mkdir(parents=True, exist_ok=True)
    for split, chosen in splits.items():
        qrels = ["query-id\tcorpus-id\tscore"]
        for row in chosen:
            context = row["context"]
            sentences = dict(zip(context["title"], context["sentences"], strict=True))
            for title, parts in sentences.items():
                corpus.setdefault(title, "".join(parts).strip())
            facts = row["supporting_facts"]
            pairs = list(zip(facts["title"], facts["sent_id"], strict=True))
            qrels += [f"{row['id']}\t{title}\t1" for title in dict.fromkeys(t for t, _ in pairs)]
            queries.append({"_id": row["id"], "text": row["question"]})
            support = [
                [title, sentences[title][number].strip()]
                for title, number in pairs
                if number < len(sentences[title])  # a few annotations point past the end
            ]
            gold.append({"_id": row["id"], "answer": row["answer"], "support": support})
        (directory / "qrels" / f"{split}.tsv").write_text("\n".join(qrels) + "\n", encoding="utf-8")
    documents = [{"_id": title, "title": title, "text": text} for title, text in corpus.items()]
    _write_jsonl(directory / "queries.jsonl", queries)
    _write_jsonl(directory / "gold.jsonl", gold)
    # Written last: its presence marks a complete conversion.
    _write_jsonl(directory / "corpus.jsonl", documents)


def load_gold(directory: Path) -> dict[str, Gold]:
    """Gold answers and supporting sentences per question id.

    Raises:
        DataError: If the file is missing or malformed.
    """
    try:
        with (directory / "gold.jsonl").open(encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
        return {
            row["_id"]: Gold(row["answer"], tuple((t, s) for t, s in row["support"]))
            for row in rows
        }
    except (OSError, KeyError, ValueError) as error:
        raise DataError(f"cannot read {directory / 'gold.jsonl'}: {error!r}") from error


def _write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _read_parquet(path: Path) -> list[dict[str, Any]]:
    try:
        from pyarrow import parquet  # noqa: PLC0415 - optional dependency
    except ImportError as error:
        raise DataError("HotpotQA needs pyarrow: uv sync --group multihop") from error
    rows: list[dict[str, Any]] = parquet.read_table(path).to_pylist()
    return rows
