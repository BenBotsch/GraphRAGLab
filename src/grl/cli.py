"""Command line: download, index, evaluate, tune, ask and serve."""

import argparse
import functools
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from grl.data import DataError, Dataset, download, load
from grl.dense import EmbeddingError, OllamaEmbedder
from grl.evaluate import Scores, markdown_table, score_method
from grl.generate import GenerationError, OllamaChat, answer_question
from grl.graph import EntityExtractor, ExtractionError, KeyphraseExtractor, OllamaEntityExtractor
from grl.pipeline import build_indexes, load_searcher
from grl.search import METHODS, GraphSettings, Method, Searcher

DATA = Path(os.environ.get("GRL_DATA", "data"))
RESULTS = Path(os.environ.get("GRL_RESULTS", "results"))
OLLAMA = os.environ.get("OLLAMA_HOST", "http://localhost:11434")


def main(argv: Sequence[str] | None = None) -> int:
    """Run one command; returns the exit code."""
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        return int(args.run(args))
    except (DataError, EmbeddingError, ExtractionError, GenerationError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="grl", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser(
        "download", help="fetch SciFact, checked against a pinned SHA-256"
    ).set_defaults(run=_download)

    index = commands.add_parser("index", help="embed the corpus and build the graph")
    index.add_argument("--extractor", choices=["keyphrase", "llm"], default="keyphrase")
    index.set_defaults(run=_index)

    evaluate = commands.add_parser("evaluate", help="score every method on the test queries")
    _graph_options(evaluate)
    evaluate.add_argument("--split", default="test", choices=["train", "test"])
    evaluate.set_defaults(run=_evaluate)

    tune = commands.add_parser("tune", help="pick the graph parameters on the train queries")
    tune.set_defaults(run=_tune)

    ask = commands.add_parser("ask", help="answer a question with citations")
    ask.add_argument("question")
    ask.add_argument("--method", choices=METHODS, default="hybrid+graph")
    ask.add_argument("-k", type=int, default=5)
    _graph_options(ask)
    ask.set_defaults(run=_ask)

    serve = commands.add_parser("serve", help="HTTP API on the built indexes")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.set_defaults(run=_serve)
    return parser


def _graph_options(parser: argparse.ArgumentParser) -> None:
    defaults = GraphSettings()
    parser.add_argument("--alpha", type=float, default=defaults.alpha)
    parser.add_argument("--graph-weight", type=float, default=defaults.weight)


def _download(_: argparse.Namespace) -> int:
    print(download(DATA))
    return 0


def _dataset(split: str = "test") -> Dataset:
    return load(DATA / "scifact", split)


def _extractor(name: str) -> EntityExtractor:
    return OllamaEntityExtractor(url=OLLAMA) if name == "llm" else KeyphraseExtractor()


def _index(args: argparse.Namespace) -> int:
    dataset = _dataset()
    build_indexes(dataset, OllamaEmbedder(url=OLLAMA), _extractor(args.extractor), DATA / "index")
    (DATA / "index" / "extractor.txt").write_text(args.extractor, encoding="utf-8")
    print(f"indexed {len(dataset.corpus)} documents with the {args.extractor} extractor")
    return 0


def _searcher(args: argparse.Namespace, dataset: Dataset) -> Searcher:
    name = (DATA / "index" / "extractor.txt").read_text(encoding="utf-8").strip()
    settings = GraphSettings(alpha=args.alpha, weight=args.graph_weight)
    return load_searcher(
        dataset, OllamaEmbedder(url=OLLAMA), _extractor(name), DATA / "index", settings
    )


def _scores(searcher: Searcher, dataset: Dataset) -> dict[str, Scores]:
    def retriever(method: Method):  # type: ignore[no-untyped-def]
        return lambda query, k: [hit.id for hit in searcher.search(query, method, k)]

    return {
        method: score_method(retriever(method), dataset.queries, dataset.qrels)  # type: ignore[arg-type]
        for method in METHODS
    }


def _evaluate(args: argparse.Namespace) -> int:
    dataset = _dataset(args.split)
    results = _scores(_searcher(args, dataset), dataset)
    table = markdown_table(results)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"metrics-{args.split}.md").write_text(table, encoding="utf-8")
    summary = {
        name: {k: v for k, v in vars(s).items() if k != "per_query_ndcg10"}
        for name, s in results.items()
    }
    (RESULTS / f"metrics-{args.split}.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(f"{len(dataset.queries)} queries, split {args.split}\n")
    print(table)
    return 0


def _ranked_ids(searcher: Searcher, query: str, k: int) -> list[str]:
    return [hit.id for hit in searcher.search(query, "hybrid+graph", k)]


def _tune(args: argparse.Namespace) -> int:
    dataset = _dataset("train")
    best: tuple[float, float, float] = (-1.0, 0.0, 0.0)
    for alpha in (0.3, 0.5, 0.7):
        for weight in (0.25, 0.5, 1.0):
            args.alpha, args.graph_weight = alpha, weight
            searcher = _searcher(args, dataset)
            scores = score_method(
                functools.partial(_ranked_ids, searcher), dataset.queries, dataset.qrels
            )
            print(f"alpha={alpha} weight={weight} nDCG@10={scores.ndcg10:.4f}")
            best = max(best, (scores.ndcg10, alpha, weight))
    print(f"best on train: alpha={best[1]} weight={best[2]} nDCG@10={best[0]:.4f}")
    return 0


def _ask(args: argparse.Namespace) -> int:
    dataset = _dataset()
    searcher = _searcher(args, dataset)
    hits = searcher.search(args.question, args.method, args.k)
    passages = [dataset.corpus[hit.id] for hit in hits]
    answer = answer_question(args.question, passages, OllamaChat(url=OLLAMA))
    print(answer.text)
    print(f"\ncited: {', '.join(answer.cited) or 'none'}; grounded: {answer.grounded}")
    return 0


def _serve(args: argparse.Namespace) -> int:
    import uvicorn  # noqa: PLC0415 - only the server needs it

    from grl.api import create_app  # noqa: PLC0415

    dataset = _dataset()
    namespace = argparse.Namespace(alpha=GraphSettings().alpha, graph_weight=GraphSettings().weight)
    app = create_app(_searcher(namespace, dataset), dataset.corpus, OllamaChat(url=OLLAMA))
    uvicorn.run(app, host=args.host, port=args.port)
    return 0
