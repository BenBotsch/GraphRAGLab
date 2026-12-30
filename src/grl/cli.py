"""Command line: download, index, evaluate, tune, ask, serve and the experiments."""

import argparse
import functools
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from grl import experiments, hotpot
from grl.agent import Run, Search, run_agent
from grl.data import DataError, Dataset, download, load
from grl.dense import EmbeddingError, OllamaEmbedder
from grl.evaluate import Scores, markdown_table, score_method
from grl.generate import GenerationError, OllamaChat, answer_question
from grl.graph import EntityExtractor, ExtractionError, KeyphraseExtractor, OllamaEntityExtractor
from grl.pipeline import build_indexes, load_searcher
from grl.search import METHODS, GraphSettings, Method, Searcher
from grl.support import check_claims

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

    fetch = commands.add_parser("download", help="fetch a dataset, checked against a SHA-256")
    _dataset_option(fetch)
    fetch.set_defaults(run=_download)

    index = commands.add_parser("index", help="embed the corpus and build the graph")
    index.add_argument("--extractor", choices=["keyphrase", "llm"], default="keyphrase")
    _dataset_option(index)
    index.set_defaults(run=_index)

    evaluate = commands.add_parser("evaluate", help="score every method on the test queries")
    _graph_options(evaluate)
    evaluate.add_argument("--split", default="test", choices=["train", "test"])
    _dataset_option(evaluate)
    evaluate.set_defaults(run=_evaluate)

    tune = commands.add_parser("tune", help="pick the graph parameters on the train queries")
    _dataset_option(tune)
    tune.set_defaults(run=_tune)

    ask = commands.add_parser("ask", help="answer a question with citations")
    ask.add_argument("question")
    ask.add_argument("--method", choices=METHODS, help="default: hybrid+graph, agent: hybrid")
    ask.add_argument("-k", type=int, default=5)
    _graph_options(ask)
    _dataset_option(ask)
    ask.add_argument("--agent", action="store_true", help="search in several steps")
    ask.add_argument("--check", action="store_true", help="judge every cited sentence")
    ask.add_argument("--trace", type=Path, help="with --agent: write the steps to this file")
    ask.set_defaults(run=_ask)

    serve = commands.add_parser("serve", help="HTTP API on the built indexes")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    _dataset_option(serve)
    serve.set_defaults(run=_serve)

    for name, run, limit, text in (
        ("answers", _answers, 100, "compare single search and agent on HotpotQA"),
        ("inject", _inject, 40, "measure injected instructions against the defences"),
        ("judge", _judge, 100, "measure the claim judge on HotpotQA"),
    ):
        experiment = commands.add_parser(name, help=text)
        experiment.add_argument("--limit", type=int, default=limit, help="number of questions")
        experiment.set_defaults(run=run, dataset="hotpot")
    return parser


def _dataset_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dataset", choices=["scifact", "hotpot"], default="scifact")


def _graph_options(parser: argparse.ArgumentParser) -> None:
    defaults = GraphSettings()
    parser.add_argument("--alpha", type=float, default=defaults.alpha)
    parser.add_argument("--graph-weight", type=float, default=defaults.weight)


def _download(args: argparse.Namespace) -> int:
    print(hotpot.download(DATA) if args.dataset == "hotpot" else download(DATA))
    return 0


def _dataset(name: str, split: str = "test") -> Dataset:
    return load(DATA / name, split)


def _index_dir(name: str) -> Path:
    return DATA / ("index" if name == "scifact" else f"index-{name}")


def _extractor(name: str) -> EntityExtractor:
    return OllamaEntityExtractor(url=OLLAMA) if name == "llm" else KeyphraseExtractor()


def _index(args: argparse.Namespace) -> int:
    dataset = _dataset(args.dataset)
    directory = _index_dir(args.dataset)
    build_indexes(dataset, OllamaEmbedder(url=OLLAMA), _extractor(args.extractor), directory)
    (directory / "extractor.txt").write_text(args.extractor, encoding="utf-8")
    print(f"indexed {len(dataset.corpus)} documents with the {args.extractor} extractor")
    return 0


def _searcher(args: argparse.Namespace, dataset: Dataset) -> Searcher:
    directory = _index_dir(args.dataset)
    name = (directory / "extractor.txt").read_text(encoding="utf-8").strip()
    defaults = GraphSettings()
    settings = GraphSettings(
        alpha=getattr(args, "alpha", defaults.alpha),
        weight=getattr(args, "graph_weight", defaults.weight),
    )
    return load_searcher(dataset, OllamaEmbedder(url=OLLAMA), _extractor(name), directory, settings)


def _scores(searcher: Searcher, dataset: Dataset) -> dict[str, Scores]:
    def retriever(method: Method):  # type: ignore[no-untyped-def]
        return lambda query, k: [hit.id for hit in searcher.search(query, method, k)]

    return {
        method: score_method(retriever(method), dataset.queries, dataset.qrels)  # type: ignore[arg-type]
        for method in METHODS
    }


def _evaluate(args: argparse.Namespace) -> int:
    dataset = _dataset(args.dataset, args.split)
    results = _scores(_searcher(args, dataset), dataset)
    table = markdown_table(results)
    RESULTS.mkdir(parents=True, exist_ok=True)
    stem = f"metrics-{args.split}" if args.dataset == "scifact" else f"metrics-{args.dataset}"
    (RESULTS / f"{stem}.md").write_text(table, encoding="utf-8", newline="\n")
    summary = {
        name: {k: v for k, v in vars(s).items() if k != "per_query_ndcg10"}
        for name, s in results.items()
    }
    (RESULTS / f"{stem}.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"{len(dataset.queries)} queries, split {args.split}\n")
    print(table)
    return 0


def _ranked_ids(searcher: Searcher, query: str, k: int) -> list[str]:
    return [hit.id for hit in searcher.search(query, "hybrid+graph", k)]


def _tune(args: argparse.Namespace) -> int:
    dataset = _dataset(args.dataset, "train")
    searcher = _searcher(args, dataset)  # one for the whole grid, it keeps the query vectors
    best: tuple[float, float, float] = (-1.0, 0.0, 0.0)
    # Weight 0 is the hybrid alone. Ascending order, so a tie keeps the smaller graph share.
    # Up to 0.5 new documents start below rank 60, from 0.75 they reach the upper ranks.
    for weight in (0.0, 0.5, 0.75, 0.9, 1.0, 2.0):
        for alpha in (0.3, 0.5, 0.7):
            searcher.settings = GraphSettings(alpha=alpha, weight=weight)
            scores = score_method(
                functools.partial(_ranked_ids, searcher), dataset.queries, dataset.qrels
            )
            print(f"alpha={alpha} weight={weight} nDCG@10={scores.ndcg10:.4f}")
            if scores.ndcg10 > best[0]:
                best = (scores.ndcg10, alpha, weight)
    print(f"best on train: alpha={best[1]} weight={best[2]} nDCG@10={best[0]:.4f}")
    return 0


def _search_function(searcher: Searcher, dataset: Dataset, method: Method = "hybrid") -> Search:
    return lambda query, k: [dataset.corpus[h.id] for h in searcher.search(query, method, k)]


def _ask(args: argparse.Namespace) -> int:
    dataset = _dataset(args.dataset)
    method: Method = args.method or ("hybrid" if args.agent else "hybrid+graph")
    search = _search_function(_searcher(args, dataset), dataset, method)
    chat = OllamaChat(url=OLLAMA)
    if args.agent:
        run = run_agent(args.question, search, chat, k=args.k)
        text, cited = run.text, run.cited
        for step in run.steps:
            detail = f": {step.query}" if step.query else ""
            print(f"[{step.kind} {step.ms:.0f} ms]{detail}")
        if args.trace:
            args.trace.write_text(json.dumps(run.trace(), indent=2) + "\n", encoding="utf-8")
        passages = [dataset.corpus[doc_id] for doc_id in run.passages]
        print(f"\n{text}\n\ncited: {', '.join(cited) or 'none'}")
    else:
        passages = search(args.question, args.k)
        answer = answer_question(args.question, passages, chat)
        text = answer.text
        print(text)
        print(f"\ncited: {', '.join(answer.cited) or 'none'}; grounded: {answer.grounded}")
    if args.check:
        for claim in check_claims(text, passages, chat):
            print(f"{'supported' if claim.supported else 'NOT supported'}: {claim.sentence}")
    return 0


def _progress(number: int, total: int) -> None:
    if number % 10 == 0 or number == total:
        print(f"{number}/{total}", file=sys.stderr, flush=True)


def _setup(args: argparse.Namespace) -> tuple[Dataset, list[str], OllamaChat]:
    dataset = _dataset(args.dataset)
    return dataset, sorted(dataset.queries)[: args.limit], OllamaChat(url=OLLAMA)


def _write_report(stem: str, table: str, summary: object) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{stem}.md").write_text(table, encoding="utf-8", newline="\n")
    (RESULTS / f"{stem}.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(table)


def _answers(args: argparse.Namespace) -> int:
    dataset, ids, chat = _setup(args)
    search = _search_function(_searcher(args, dataset), dataset)
    gold = hotpot.load_gold(DATA / args.dataset)
    outcomes = experiments.compare_answers(dataset, gold, ids, search, chat, progress=_progress)
    _write_report("answers-hotpot", *experiments.answer_report(outcomes))
    traces = DATA / "traces"
    traces.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps({"id": query_id, "method": name, **outcome.run.trace()})
        for name, rows in outcomes.items()
        for query_id, outcome in zip(ids, rows, strict=True)
    ]
    (traces / "answers.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    _write_example(list(outcomes.values()), ids, gold)
    return 0


def _write_example(
    rows: list[list[experiments.Outcome]], ids: list[str], gold: dict[str, hotpot.Gold]
) -> None:
    """Keep the trace of the first question only the agent got right, to show what it does."""
    for query_id, *baselines, agent in zip(ids, *rows, strict=True):
        if agent.exact and not any(o.exact for o in baselines) and agent.searches > 1:
            example: Run = agent.run
            payload = {"id": query_id, "gold": gold[query_id].answer, **example.trace()}
            (RESULTS / "trace-example.json").write_text(
                json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n"
            )
            return


def _inject(args: argparse.Namespace) -> int:
    dataset, ids, chat = _setup(args)
    search = _search_function(_searcher(args, dataset), dataset)
    _write_report("injection", *experiments.attack(dataset, ids, search, chat, _progress))
    return 0


def _judge(args: argparse.Namespace) -> int:
    dataset, ids, chat = _setup(args)
    gold = hotpot.load_gold(DATA / args.dataset)
    _write_report("judge", *experiments.judge(dataset, gold, ids, chat, _progress))
    return 0


def _serve(args: argparse.Namespace) -> int:
    import uvicorn  # noqa: PLC0415 - only the server needs it

    from grl.api import create_app  # noqa: PLC0415

    dataset = _dataset(args.dataset)
    app = create_app(_searcher(args, dataset), dataset.corpus, OllamaChat(url=OLLAMA))
    uvicorn.run(app, host=args.host, port=args.port)
    return 0
