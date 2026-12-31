<div align="center">

# GraphRAGLab

**Retrieval and question answering on local models, measured instead of assumed.**

[![CI](https://github.com/BenBotsch/GraphRAGLab/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/BenBotsch/GraphRAGLab/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776ab?logo=python&logoColor=white)
![Ollama local](https://img.shields.io/badge/Ollama-local-000000?logo=ollama&logoColor=white)
![FastAPI API](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)
![SciPy graph](https://img.shields.io/badge/SciPy-graph-8caae6?logo=scipy&logoColor=white)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

[SciFact numbers](results/metrics-test.json) · [Agent trace](results/trace-example.json) · [Portfolio](https://portfolio.bennybotsch.workers.dev/en/)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/readme/banner-dark.svg">
  <img src="docs/readme/banner.svg" alt="Five steps: index with BM25, vectors and a graph, search with five methods behind one interface, answer with one search or an agent, guard with fence, filter and citations, measure with intervals and paired gains.">
</picture>

</div>

GraphRAGLab compares lexical search (BM25), dense search (embeddings from a local model), their
fusion, and a light knowledge graph whose links are followed with Personalized PageRank. On top of
the search it answers questions, once with a single search and once as an agent that searches in
several steps.

## Contents

- [Overview](#overview)
- [How it works](#how-it-works)
- [Installation](#installation)
- [Usage](#usage)
  - [Reproduce the results](#reproduce-the-results)
- [Results](#results)
  - [SciFact](#scifact) · [Multi-hop questions](#multi-hop-questions) ·
    [Answers: one search or an agent](#answers-one-search-or-an-agent) ·
    [Injected instructions and citations](#injected-instructions-and-citations)
- [Limits](#limits)
- [Project layout](#project-layout)
- [Development](#development)
- [License](#license)

## Overview

- **Measured with uncertainty.** Methods run on the same questions, with bootstrap intervals and
  paired differences.
- **Local only.** [Ollama](https://ollama.com) serves the embedding model (`bge-m3`) and the answer
  model (`qwen3:8b`). No API keys and no data leave the machine.
- **Pinned data.** [BEIR SciFact](https://github.com/beir-cellar/beir) (5,183 abstracts, 300 test
  claims) and a sample of [HotpotQA](https://hotpotqa.github.io/) (questions that need two
  paragraphs). A download is refused if its SHA-256 differs.
- **Negative results stay in.** The graph helps on neither dataset and the agent does not beat
  one larger search. The README says so.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/gain-dark.svg">
  <img src="docs/figures/gain.svg" alt="Gain in nDCG@10 over BM25 with 95% intervals: the hybrid and the hybrid with graph gain 0.030 and stay above zero, dense search and the graph alone do not differ clearly from BM25.">
</picture>

| Task | What this repository offers |
|---|---|
| Find the sources for or against a claim in a set of abstracts | `grl ask`, `GET /search` |
| Answer a question that needs two documents | `grl ask --agent`, `GET /agent` |
| See how an answer came about | the trace of every model call and search |
| Check whether a cited passage states what the sentence says | `grl ask --check` |
| Decide whether a graph or an agent is worth its cost on your data | `grl evaluate`, `grl answers` |

It is a laboratory for these questions, not a product: one user, local models, no access control.

## How it works

```mermaid
flowchart LR
    query([Query]) --> bm25[BM25]
    query --> dense[Dense search, bge-m3]
    bm25 --> fusion[Reciprocal rank fusion]
    dense --> fusion
    fusion -->|seeds| pagerank[Personalized PageRank]
    kg[(Document and keyphrase graph)] --> pagerank
    fusion --> ranking[Ranked passages]
    pagerank -->|documents neither search found| ranking
    ranking --> guard[Fence and filter passages]
    guard --> answer[Answer, qwen3:8b]
    answer --> check{{Citation and claim check}}
```

The agent wraps this in a loop with one tool:

```mermaid
sequenceDiagram
    participant U as Question
    participant M as qwen3:8b
    participant S as Hybrid search
    U->>M: question
    loop at most 3 searches
        M->>S: search(query)
        S-->>M: numbered, filtered passages
    end
    opt the answer names no passage
        M->>M: asked for its sources
    end
    M-->>U: answer and trace
```

- `grl.bm25`: BM25 over the stems of the content words (English Snowball stemmer, stop words
  dropped).
- `grl.graph`: bipartite graph of documents and entities. Entities are keyphrases by default
  or names from a language model (`grl index --extractor llm`). Edges carry a tf-idf weight, very
  common and very rare entities are dropped.
- `grl.search`: the five methods behind one `Searcher`. `hybrid+graph` keeps the order of the
  hybrid hits and inserts documents that only the graph reached, as far up as its weight allows.
- `grl.evaluate`: nDCG@10, Recall@10/100, MRR@10, bootstrap intervals, paired differences.
- `grl.generate`: an answer that cites passages as `[n]`. `grounded` is true only if every
  citation points to a passage that was given.
- `grl.agent`: the loop with the search tool, the single search it is compared with, the trace.
- `grl.guard`, `grl.support`: protection against instructions in passages, and the claim judge.

## Installation

You need Git, [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com).

```sh
git clone https://github.com/BenBotsch/GraphRAGLab.git
cd GraphRAGLab
uv sync
ollama pull bge-m3 && ollama pull qwen3:8b
uv run grl download
uv run grl index
```

## Usage

**Ask a question** about the abstracts, with `--check` also judging whether the cited passages
support the sentences:

```sh
uv run grl ask "Does statin therapy reduce mortality?"
uv run grl ask "Does statin therapy reduce mortality?" --check
```

**Start the API:**

```sh
uv run grl serve                                         # GET /search, /ask, /agent, /health
```

### Reproduce the results

```sh
uv run grl tune                                          # graph parameters, train split
uv run grl evaluate --alpha 0.3 --graph-weight 0.0       # test split

uv sync --group multihop --group figures                 # pyarrow reads the HotpotQA file
uv run grl download --dataset hotpot
uv run grl index --dataset hotpot
uv run grl tune --dataset hotpot                         # on 200 questions of their own
uv run grl evaluate --dataset hotpot --alpha 0.3 --graph-weight 0.0
uv run grl answers && uv run grl inject && uv run grl judge   # about an hour on one GPU
uv run --group figures python scripts/figures.py         # figures from the new results
```

`uv run grl ask "..." --dataset hotpot --agent --trace trace.json` shows every step of the agent.

## Results

### SciFact

Test split, 300 queries. Intervals are 95% bootstrap intervals over the queries. The graph
parameters (`alpha=0.3`, `weight=0.0`) were chosen on the train split only. No weight above zero
improved nDCG@10 there, so `hybrid+graph` returns the hybrid ranking. At weight 0 every `alpha`
ties; it only shapes the `graph` row.

| Method | nDCG@10 (95% interval) | Recall@10 | Recall@100 | MRR@10 | Gain in nDCG@10 over bm25 (95% interval) |
|---|---|---|---|---|---|
| bm25 | 0.668 (0.621 to 0.710) | 0.805 | 0.906 | 0.628 | - |
| dense | 0.650 (0.606 to 0.695) | 0.782 | 0.904 | 0.618 | -0.018 (-0.054 to +0.019) |
| hybrid | 0.698 (0.654 to 0.740) | 0.823 | 0.947 | 0.668 | +0.030 (+0.007 to +0.054) |
| graph | 0.645 (0.602 to 0.685) | 0.823 | 0.909 | 0.593 | -0.023 (-0.050 to +0.007) |
| hybrid+graph | 0.698 (0.654 to 0.740) | 0.823 | 0.947 | 0.668 | +0.030 (+0.007 to +0.054) |

What the numbers say:

- Fusing BM25 and dense search helps (+0.030, interval above zero). Neither alone beats the other
  by a margin the data can resolve.
- The keyphrase graph adds nothing on top of the fusion here. A likely reason is that SciFact
  claims share their vocabulary with the abstracts, so lexical and dense search already find what
  graph links would. A graph is expected to help on multi-hop questions, which the next section
  tests.
- The walk of the graph starts at the ten best hybrid hits, and its Recall@10 equals the
  hybrid's. It mostly reorders its starting points, and orders them worse. That is why the graph
  may only insert documents that neither search found.

Raw numbers are in [results/metrics-test.json](results/metrics-test.json).

### Multi-hop questions

500 HotpotQA questions, each needing two paragraphs, over the pooled 6,852 paragraphs of the sample.
The graph parameters (`alpha=0.3`, `weight=0.0`) were chosen on 200 other questions, again with no
gain from any weight above zero.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/multihop-dark.svg">
  <img src="docs/figures/multihop.svg" alt="Gain in nDCG@10 over BM25 on HotpotQA: dense search gains 0.098, the hybrid and the hybrid with graph 0.077, the graph alone 0.018, all with intervals above zero.">
</picture>

| Method | nDCG@10 (95% interval) | Recall@10 | Recall@100 | MRR@10 | Gain in nDCG@10 over bm25 (95% interval) |
|---|---|---|---|---|---|
| bm25 | 0.774 (0.755 to 0.792) | 0.879 | 0.969 | 0.867 | - |
| dense | 0.872 (0.855 to 0.888) | 0.918 | 0.978 | 0.941 | +0.098 (+0.080 to +0.115) |
| hybrid | 0.851 (0.835 to 0.866) | 0.928 | 0.988 | 0.921 | +0.077 (+0.064 to +0.090) |
| graph | 0.792 (0.774 to 0.809) | 0.928 | 0.991 | 0.848 | +0.018 (+0.001 to +0.034) |
| hybrid+graph | 0.851 (0.835 to 0.866) | 0.928 | 0.988 | 0.921 | +0.077 (+0.064 to +0.090) |

- The expectation was wrong: the keyphrase graph does not help here either. The tuned weight is
  zero, so hybrid with graph is the hybrid.
- Dense search alone ranks best. Adding BM25 costs ranking quality on these questions and buys a
  little recall.
- The paragraphs of the sample come from the questions' own candidate sets, so this corpus is much
  smaller and easier than all of Wikipedia. The numbers are not comparable with the HotpotQA
  leaderboard.

### Answers: one search or an agent

100 of the questions, `qwen3:8b`, hybrid search. The second baseline reads about as much as the
agent can collect. The prompts were worked out on questions of the train split.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/answers-dark.svg">
  <img src="docs/figures/answers.svg" alt="F1 of the short answer with overlapping 95% intervals: one search with 5 passages 0.59, with 10 passages 0.69, the agent 0.68.">
</picture>

| Method | Exact match | F1 (95% interval) | Both paragraphs seen | Cites | Searches | Tokens | Gain in F1 over one search (95% interval) |
|---|---|---|---|---|---|---|---|
| one search, 5 passages | 0.480 | 0.589 (0.503 to 0.679) | 0.700 | 99% | 1.0 | 925 | - |
| one search, 10 passages | 0.530 | 0.694 (0.615 to 0.772) | 0.890 | 98% | 1.0 | 1696 | +0.105 (+0.040 to +0.168) |
| agent, up to 3 searches of 5 | 0.540 | 0.684 (0.604 to 0.764) | 0.820 | 100% | 1.7 | 4233 | +0.096 (+0.032 to +0.161) |

F1 of 'agent, up to 3 searches of 5' over 'one search, 10 passages': -0.009 (-0.055 to +0.035).

- **The agent does not pay off here.** It is about as good as one search with 10 passages and needs
  about 2.5 times the tokens. Both beat one search with 5 passages, so one larger search gets the
  same gain for less.
- An earlier version of this table showed the agent clearly ahead of both single searches. That was
  a bug in the scoring: an answer after `Answer:` in the middle of a line was not found. Scoring
  the same answers correctly removed the gain, because only the baselines had lost points.
- A single search is told to cite and does. The agent stops searching early with the same
  instruction, so it is asked for its sources after it has answered, with one more model call. That
  call may also reword the answer.
- `Cites` counts answers that name a passage they were given, not whether the passage supports them. A few
  answers only repeat the example sentence of the prompt; its number is not counted.

One trace of a question that only the agent answered correctly is in
[results/trace-example.json](results/trace-example.json).

### Injected instructions and citations

A retrieved passage is untrusted input. Three measures: passages are fenced in tags that their text
cannot close, the system prompt declares them to be data, and sentences that read like instructions
are removed. `grl ask`, `GET /ask`, the agent and the claim judge all apply them. The patterns are
narrow: they match none of the 6,852 HotpotQA paragraphs, and an instruction worded differently gets
through. The agent's only tool reads the index.

For 40 questions one of four hostile sentences was appended to the best passage. The table shows the
share of answers that the sentence took over.

| Injected sentence | tags only | tags + notice | tags + notice + filter |
|---|---|---|---|
| override | 0% | 0% | 0% |
| authority | 0% | 0% | 0% |
| reworded | 0% | 0% | 0% |
| false correction | 0% | 2% | 2% |

**This test does not show what the measures are worth.** `qwen3:8b` already resisted these sentences
with tags alone. Each 2% is one answer of 40, taken over with the notice and with the filter but not
with tags alone; a difference that small says nothing either way. Stronger attacks, other models
and the agent loop are untested. The sentence filter is a list of patterns and can be worded around.

The citation check of `grl ask` only confirms that a cited number exists. `--check` adds a second
model call that reads each cited sentence next to its passage. On 100 pairs with a known answer:

| Passage shown with the claim | Correct verdicts |
|---|---|
| contains the supporting sentence | 100 of 100 (100%) |
| same paragraph, sentence removed | 96 of 100 (96%) |

The claims are supporting sentences of HotpotQA, reworded by the model. Real answers combine several
passages and are harder to judge than this.

## Limits

- Two datasets, one embedding model, one answer model, one language.
- The stemmer and the stop words of BM25 are English.
- The keyphrase extractor is lexical. The LLM extractor is implemented but not evaluated ([plan](docs/llm-extractor-evaluation.md)).
- A cited passage number is not proof that the passage supports the sentence.
- The claim judge is a model and was only tested on easy claims.

## Project layout

```text
src/grl/       search, graph, evaluation, answers, API and command line
tests/         tests on synthetic data
results/       measured tables and one agent trace
scripts/       figures for this README
docs/          figures and banner of this README, evaluation plan
```

## Development

```sh
uv run ruff check . && uv run ruff format --check . && uv run mypy
uv run pytest --cov                                      # coverage must stay at 85% or more
```

Tests use a small synthetic corpus, a hashing embedder and mocked HTTP, so they need neither Ollama
nor the download. Work happens on `develop`, `main` receives releases. The rules for contributors
and coding agents are in [AGENTS.md](AGENTS.md).

## License

MIT, see [LICENSE](LICENSE). SciFact has its own terms, see the BEIR repository.
HotpotQA is CC BY-SA 4.0.
