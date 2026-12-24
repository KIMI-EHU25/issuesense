# Retrieval

IssueSense's R2b retrieval layer adds dense and hybrid retrieval beside the
existing BM25 index. It is an evaluation/harness change first: the product
search path is unchanged until the R2b shipping decision. The frozen
experimental rules are in [`eval/protocol-r2b.md`](../eval/protocol-r2b.md).

## Texts and vectors

Dense retrieval never needs to retain document text in the index. A document is

```
(clean(title) + "\n" + clean(body)).strip()
```

and is identified by `sha256(text.encode("utf-8"))`. `clean` is the R2a BM25
cleaner (`r2a-bm25-clean-v1`) without lowercasing or stemming. The query side is
the cleaned creation-state title or creation title+body; the 35 long-error
blocks are the same blocks as R2a1. The corrected universe is 32,954 distinct
document texts (33,141 historical state slots plus 33 snapshot-only current
texts) and 470 query-only texts, for 33,424 texts total.

Two pinned local models are used (all files are verified by size and SHA-256
before loading; the registry is `issuesense.embeddings.registry`):

| key | repository | revision | dims | licence |
|---|---|---|---|---:|---|
| granite | `ibm-granite/granite-embedding-small-english-r2` | `2ab6fa8…` | 384 | Apache-2.0 |
| gte | `Alibaba-NLP/gte-modernbert-base` | `e7f32e3…` | 768 | Apache-2.0 |

`eval/r2b-models.json` records all six pinned file hashes per model, sizes,
licences and the installed library versions. Models are loaded offline with
`local_files_only=True`, `trust_remote_code=False`, float32 weights and the CLS
first-token pooling/L2 normalisation described by the protocol. No model is
fine-tuned. Budgets are padded/truncated token limits of 512 and 2048.

## Dense index files

Each dense configuration has one deterministic key: the SHA-256 of the canonical
JSON of the configuration (model, revision, file hashes, budget, cleaning and
digest versions, pooling, normalisation, number type and dimensions). It lives
under:

```
data/embeddings/<index_key>/
  manifest.json       config, dimensions, text_count, text_digests, vector_sha256
  vectors.npy         float32 [text_count, dimensions], row order = text_digests
  parts/              only while a resumable build is in progress
  BUILDING.json       only while a build is in progress
```

`build_dense_index` writes chunks atomically, skips completed chunks on a
restart and only publishes the manifest at the end. The 2048 build reuses the
512 vectors only for texts with at most 512 tokens; an explicit digest allow-list
prevents copying any other vector. `load_dense_index` rejects a wrong schema,
index key, config, dimensions, digest list, count, vector SHA-256, dtype, shape,
non-finite or non-unit vectors. All index reads use these checks; an index is
immutable once published.

Scores are float64 dot products of the float32 unit vectors, rounded to six
decimal places for ordering. Higher is first and equal scores tie to the lower
issue number. There is no similarity threshold. Empty text has no vector and an
empty query returns no results. Snapshot retrieval uses current issue text and
the issue must exist at the query's creation time. Replay uses the text state
that was valid strictly before that time (and is used only by evaluation).

## Hybrid

Hybrid is reciprocal-rank fusion:

```
score(issue) = sum over lists containing it of 1 / (k + rank)
```

with `k` in `{20, 60}` and list depth in `{50, 100}`. BM25 contributes only
issues with a positive BM25 score. Missing from a list adds zero. Ties go to the
lower issue number. R2b evaluates all 16 combinations per dense setting; the
frozen final choice is in `eval/final-settings-r2b.json`.

## Retriever contract

`issuesense.retrieval.dense.DenseRetriever` and
`issuesense.retrieval.hybrid.HybridRetriever` implement the existing
`contracts.Retriever` protocol.

```python
from issuesense.embeddings.registry import DENSE_SETTINGS
from issuesense.retrieval.dense import DenseRetriever
from issuesense.retrieval.hybrid import HybridRetriever

dense = DenseRetriever(engine, DENSE_SETTINGS[dense_index], device="mps")
ready = dense.readiness("astral-sh/ruff")
# IndexReadiness.status is ready / model_missing / missing / loading / incompatible
result = dense.search("astral-sh/ruff", query_text, limit=10)
```

`DenseRetriever.readiness` reports `model_missing` when the pinned files fail
verification, `missing` when no index/registration exists, `loading` while the
BUILDING marker is present, and `incompatible` for a malformed manifest, wrong
config/dimensions, stale repository fingerprint, wrong issue count or missing
vectors. A search raises `RetrieverUnavailableError` rather than answering from
an unfit index. Readiness is cached once loaded. `HybridRetriever` only answers
when both component retrievers are ready and returns RRF ranks with
`RetrieverName.HYBRID`. Component output is requested at the configured depth.
The contract `RetrievalResult` contains issue references/ranks and index ids,
not document text.

## Commands

```bash
# build the four indices (one model at a time; resumable)
.venv/bin/python eval/build_r2b_embeddings.py --model granite \
  --stats-output runs/r2b/build-granite.json
.venv/bin/python eval/build_r2b_embeddings.py --model gte \
  --stats-output runs/r2b/build-gte.json

# evaluate from stored vectors: selections, frozen settings, panels and analyses
.venv/bin/python eval/evaluate_r2b.py
.venv/bin/python eval/r2b_long_error.py

# optional DB mirror: only embedding_index and issue_embedding
.venv/bin/python eval/populate_embeddings_db.py
.venv/bin/python eval/pgvector_check.py

# final-system single-query speed (models/indexes loaded; 439 title queries)
.venv/bin/python eval/r2b_speed.py --device mps --output runs/r2b/speed-mps.json
.venv/bin/python eval/r2b_speed.py --device cpu --output runs/r2b/speed-cpu.json
```

All evaluation files are deterministic JSON/JSONL. The four dense settings are
ordered 0 granite-512, 1 granite-2048, 2 gte-512, 3 gte-2048; RRF settings are
ordered dense index, k, depth (k 20 then 60; depth 50 then 100). Tests live in
`tests/test_embeddings_texts.py`, `tests/test_dense_index.py`,
`tests/test_dense_evaluation.py`, `tests/test_dense_pgvector.py` and
`tests/test_retrievers.py`.

## Boundaries

- Dense search uses snapshot/current text; Replay exists only in evaluation.
- The contract `Retriever.search(repository, query, limit)` has no query-issue
  time, so it ranks all current issues. The evaluation-only Snapshot candidate
  filter (created strictly before the query issue) is applied by the evaluator,
  not by this production-facing search interface.
- A content change requires a new index under its new config/content check.
- The PG mirror is optional for the R2b benchmark. pgvector is exact `<=>`
  cosine. Scores are compared before rounding within `0.000001`; order may differ
  only for file-score gaps below `0.000002` (those cases are listed separately).
- Dense and hybrid retrieval are not enabled in the product until the R2b
  shipping gate is passed.

## Frozen R2b settings and local gate result

- R2a1 BM25 remains setting **60**.
- Final dense setting **1** (granite, 2048). Both repositories selected dense 1
  on the other repository, so the cross-scored dense result is the same.
- Final hybrid setting **13** (dense 3/gte-2048, k=20, depth=100, BM25=60).
  The cross-scored hybrid selections were setting 11 on ruff (the uv choice)
  and setting 13 on uv (the ruff choice).
- Main cross-scored Replay/title Hit@5: dense **0.4533** vs BM25 **0.4009**
  (+0.0524, 95% CI [0.0045, 0.0989]); hybrid **0.4670** vs **0.4009**
  (+0.0661, 95% CI [0.0268, 0.1040]).
- The local shipping check passes all five conditions for dense. Hybrid passes
  the retrieval, speed and rebuild conditions but fails the all-mode long-error
  condition (Snapshot top-5 hit count 11 versus BM25 14; limit 12; Replay 12
  passes). The conservative all-mode reading therefore selects **dense**.
  The detailed report records the Replay-only reading as an explicit caveat
  for Manager adjudication.
