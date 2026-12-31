# Evaluating the LLM entity extractor: plan

Status: **planned, nothing run** (2026-12-31). `OllamaEntityExtractor` is implemented and selected
with `grl index --extractor llm`, but its retrieval quality has not been measured.

## Question

Does a graph over entities named by a language model (`qwen3:8b`) rank documents better than the
graph over keyphrases?

## What a result can and cannot show

- `hybrid+graph` can hardly move. The graph only inserts documents that the fused list of BM25 and
  dense search does not contain (`Searcher.search` in `src/grl/search.py`), and that list holds the
  first 100 hits of both. Recall@100 of the hybrid is already 0.988 on HotpotQA and 0.947 on
  SciFact, which leaves at most 1.2% and 5.3% of the relevant documents to add.
- The informative comparison is therefore the `graph` row: keyphrases against model entities.

## Changes needed before a run

| Change | Reason |
|---|---|
| Cache extractions on disk, keyed by model, prompt and text, and resume from it | One `ExtractionError` aborts `grl index`, and no graph is saved |
| Retry a bad reply, then skip the text and report how many were skipped | A single malformed JSON reply among thousands of texts is likely |
| Reuse the cache for queries | `grl tune` extracts every query again for each of its 18 parameter pairs: 14,562 calls instead of 809 on SciFact |
| Separate index directory and result file names per extractor | The run would overwrite the keyphrase index and the published `results/metrics-*` files |
| A domain-neutral prompt for HotpotQA, worked out on the train split only | The current prompt asks for biomedical entities |
| Tune `alpha` on the `graph` method as well | `grl tune` scores only `hybrid+graph`; at weight 0 every `alpha` ties, so the `graph` row would stay untuned |

Each change gets tests with a mocked Ollama.

## Procedure

1. Make the changes above.
2. Pilot on 50 HotpotQA paragraphs: seconds per call, share of failed replies, number of entities
   and share of documents with at least one link. Decide about the full run from these numbers.
3. Build the full index.
4. Tune on the train split, for both extractors: `alpha` and the graph weight for `hybrid+graph`,
   and `alpha` on its own for `graph`.
5. Evaluate once on the test split with the chosen parameters.
6. Report both extractors side by side, with the files written by `grl evaluate`, and update
   "Limits" in the README.

HotpotQA comes first because its questions need two paragraphs. SciFact follows only if wanted; it
can keep the existing prompt.

## Cost

| Dataset | Texts | Model calls with cache |
|---|---|---|
| HotpotQA | 6,852 paragraphs, 200 train and 500 test questions | about 7,550 |
| SciFact | 5,183 abstracts, 809 train and 300 test claims | about 6,300 |

The duration is **not measured**. Assuming 2 to 5 seconds per call on a free GPU, HotpotQA takes
about 4 to 10 hours and SciFact about 3 to 9 hours. On a GPU shared with other jobs it can take
days. The pilot replaces this assumption.

## Other limits to keep in mind

- The extractor reads only the first 2,000 characters of a text. This cuts 748 of the 5,183
  SciFact abstracts and 28 of the 6,852 HotpotQA paragraphs.
- Entities link documents only when the names match exactly, and names found in one document are
  dropped. A model that words the same entity differently yields a sparse graph.
