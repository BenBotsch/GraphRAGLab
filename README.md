<div align="center">

# GraphRAGLab

**Retrieval for scientific claims, measured instead of assumed.**

[![CI](https://github.com/BenBotsch/GraphRAGLab/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/BenBotsch/GraphRAGLab/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-3776ab)
![Runs locally with Ollama](https://img.shields.io/badge/runs-locally-1baf7a)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

[Results](#results) · [How it works](#how-it-works) · [Quick start](#quick-start) ·
[Development](#development) · [Limits](#limits)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/gain-dark.svg">
  <img src="docs/figures/gain.svg" alt="Gain in nDCG@10 over BM25 with 95% intervals: the hybrid and the hybrid with graph gain 0.030 and stay above zero, dense search and the graph alone do not differ clearly from BM25.">
</picture>

</div>

GraphRAGLab compares lexical search (BM25), dense search (embeddings from a local model), their
fusion, and a light knowledge graph whose links are followed with Personalized PageRank. Answers
cite the passages they use, and the citations are checked.

- **Measured with uncertainty.** Every method runs on the same 300 claims, with bootstrap intervals
  and paired differences.
- **Local only.** [Ollama](https://ollama.com) serves the embedding model (`bge-m3`) and the answer
  model (`qwen3:8b`). No API keys and no data leave the machine.
- **Pinned data.** [BEIR SciFact](https://github.com/beir-cellar/beir) has 5,183 abstracts and 300
  test claims with relevance judgements. The download is refused if its SHA-256 differs.
- **Negative results stay in.** The graph does not help here, and the README says so.

More of my projects are on [my portfolio](https://portfolio.bennybotsch.workers.dev/en/).

## Results

Test split, 300 queries. Intervals are 95% bootstrap intervals over the queries. The graph
parameters (`alpha=0.3`, `weight=0.25`) were chosen on the train split only.

| Method | nDCG@10 (95% interval) | Recall@10 | Recall@100 | MRR@10 | Gain in nDCG@10 over bm25 (95% interval) |
|---|---|---|---|---|---|
| bm25 | 0.642 (0.595 to 0.689) | 0.769 | 0.869 | 0.606 | - |
| dense | 0.650 (0.606 to 0.695) | 0.782 | 0.904 | 0.618 | +0.008 (-0.029 to +0.046) |
| hybrid | 0.672 (0.627 to 0.717) | 0.801 | 0.944 | 0.640 | +0.030 (+0.006 to +0.054) |
| graph | 0.630 (0.586 to 0.673) | 0.801 | 0.890 | 0.581 | -0.013 (-0.040 to +0.016) |
| hybrid+graph | 0.672 (0.627 to 0.716) | 0.801 | 0.944 | 0.640 | +0.030 (+0.006 to +0.054) |

What the numbers say:

- Fusing BM25 and dense search helps (+0.030, interval above zero). Neither alone beats the other
  by a margin the data can resolve.
- The keyphrase graph adds nothing on top of the fusion here. SciFact claims share their
  vocabulary with the abstracts, so lexical and dense search already find what graph links would.
  A graph is expected to help on multi-hop questions, which this dataset does not contain.
- The graph alone has the same Recall@10 as the hybrid, so it finds the right documents but ranks
  them worse. That is why it is used for expansion and not as a replacement.

Raw numbers are in [results/metrics-test.json](results/metrics-test.json).

## How it works

```mermaid
flowchart LR
    query([Query]) --> bm25[BM25]
    query --> dense[Dense search, bge-m3]
    bm25 --> fusion[Reciprocal rank fusion]
    dense --> fusion
    fusion -->|seeds| pagerank[Personalized PageRank]
    kg[(Document and keyphrase graph)] --> pagerank
    pagerank --> ranking[Ranked passages]
    ranking --> answer[Answer, qwen3:8b]
    answer --> check{{Citation check}}
```

- `grl.graph`: bipartite graph of documents and entities. Entities are keyphrases by default
  or names from a language model (`grl index --extractor llm`). Edges carry a tf-idf weight, very
  common and very rare entities are dropped.
- `grl.search`: the five methods behind one `Searcher`.
- `grl.evaluate`: nDCG@10, Recall@10/100, MRR@10, bootstrap intervals, paired differences.
- `grl.generate`: an answer that cites passages as `[n]`. `grounded` is true only if every
  citation points to a passage that was given. It does not check that the claim matches the
  passage.

## Quick start

Needs [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com).

```sh
uv sync
ollama pull bge-m3 && ollama pull qwen3:8b

uv run grl download
uv run grl index
uv run grl ask "Does statin therapy reduce mortality?"
uv run grl serve                                         # GET /search, /ask, /health
```

To reproduce the results:

```sh
uv run grl tune                                          # graph parameters, train split
uv run grl evaluate --alpha 0.3 --graph-weight 0.25      # test split
uv run --group figures python scripts/figures.py         # figure from the new results
```

## Development

```sh
uv run ruff check . && uv run ruff format --check . && uv run mypy
uv run pytest --cov                                      # coverage must stay at 85% or more
```

Tests use a small synthetic corpus, a hashing embedder and mocked HTTP, so they need neither Ollama
nor the download. Work happens on `develop`, `main` receives releases. The rules for contributors
and coding agents are in [AGENTS.md](AGENTS.md).

```text
src/grl/       search, graph, evaluation, answers, API and command line
tests/         tests on synthetic data
results/       metrics of the test split
scripts/       figures for this README
```

## Limits

- One dataset, one embedding model, one language.
- The keyphrase extractor is lexical. The LLM extractor is implemented but not evaluated.
- Citation checking confirms that a cited passage exists, not that it supports the claim.

## License

MIT, see [LICENSE](LICENSE). SciFact has its own terms, see the BEIR repository.
