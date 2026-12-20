# GraphRAGLab

Retrieval for scientific claims, measured instead of assumed. The project compares lexical search
(BM25), dense search (embeddings from a local model), their fusion, and a light knowledge graph
whose links are followed with Personalized PageRank. Answers cite the passages they use, and the
citations are checked.

Everything runs locally: [Ollama](https://ollama.com) serves the embedding model (`bge-m3`) and
the answer model (`qwen3:8b`). No API keys and no data leave the machine.

## Data

[BEIR SciFact](https://github.com/beir-cellar/beir): 5,183 abstracts, 300 test claims with
relevance judgements. The download is pinned to a SHA-256 and refused if it differs.

## Result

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

Raw numbers are in `results/metrics-test.json`.

## Method

```text
query ──> BM25 ─────────┐
      └─> bge-m3 dense ─┴─> reciprocal rank fusion ──> seeds ──> Personalized PageRank ──> ranking
                                                                     ▲
                                  document–keyphrase graph (tf-idf edge weights)
```

- `grl.graph`: bipartite graph of documents and entities. Entities are keyphrases by default
  or names from a language model (`grl index --extractor llm`). Edges carry a tf-idf weight, very
  common and very rare entities are dropped.
- `grl.search`: the five methods behind one `Searcher`.
- `grl.evaluate`: nDCG@10, Recall@10/100, MRR@10, bootstrap intervals, paired differences.
- `grl.generate`: an answer that cites passages as `[n]`. `grounded` is true only if every
  citation points to a passage that was given. It does not check that the claim matches the
  passage.

## Use

```text
uv sync
ollama pull bge-m3 && ollama pull qwen3:8b

uv run grl download
uv run grl index
uv run grl tune                                          # graph parameters, train split
uv run grl evaluate --alpha 0.3 --graph-weight 0.25      # test split
uv run grl ask "Does statin therapy reduce mortality?"
uv run grl serve                                         # GET /search, /ask, /health
```

Checks: `uv run ruff check .`, `uv run ruff format --check .`, `uv run mypy`, `uv run pytest`
(coverage must stay at 85% or more). Tests use a small synthetic corpus, a hashing embedder and
mocked HTTP, so they need neither Ollama nor the download.

## Limits

- One dataset, one embedding model, one language.
- The keyphrase extractor is lexical. The LLM extractor is implemented but not evaluated.
- Citation checking confirms that a cited passage exists, not that it supports the claim.

## Licence

MIT. SciFact has its own terms, see the BEIR repository.
