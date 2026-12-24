# R2b protocol — dense and hybrid retrieval

Frozen 2026-12-24, before any dense or hybrid score. R2a.1 is accepted and
all gates G1–G3 are open. This protocol adds dense and hybrid systems to the
frozen R2a1 BM25 evaluation. It does not alter dev-v1, R2a/R2a1 results,
R2a1 settings, the tokenizer, or `eval/protocol-github.md`.

## 1. Fixed inputs

- Dataset: `eval/datasets/dev-v1.json`, 439 queries, 439 title-eligible and
  436 title_body-eligible. `title_body` is evaluated only when
  `title_body` is in the query's `eligible_forms`, exactly as in R2a.
- BM25 settings: the 72 H2 settings from R2a1 (tokenizers A/B2), in their
  frozen order. The R2a1 final BM25 setting is index 60; the R0 setting is
  index 0. `eval/final-setting-r2a1.json` is the frozen final setting file.
- Evaluation database: `issuesense_eval` (data fingerprint unchanged).
  Only `embedding_index` and `issue_embedding` may be populated there.
- All R2a metric, bootstrap (10,000 cluster resamples, seed 20261224),
  sensitivity and reporting conventions apply. No text is written to logs,
  result files or reports.
- This round measures existing pretrained models only; nothing is trained
  or fine-tuned.

## 2. Models and dense settings (D2)

Exactly these two models and revisions, loaded only from the local
`ISSUESENSE_MODELS_DIR` with `local_files_only=True`, `trust_remote_code=False`
and offline mode. Before loading, the model directory's files must match
the provided `SHA256SUMS`: all of config.json, 1_Pooling/config.json,
tokenizer.json, tokenizer_config.json, special_tokens_map.json and
model.safetensors. The two safetensors sizes (95,332,048 and 298,041,568
bytes) and SHA-256 values (dcbfaf2e…9ebb5f and 3e85899d…a724ba) are checked.
Every file hash, size, library version and licence is recorded in the
report; no code from the model repositories is executed.

| dense index | model | revision | dim | budget |
|---:|---|---|---:|---:|
| 0 | ibm-granite/granite-embedding-small-english-r2 | 2ab6fa8ea2d674564defd37171ae19079b864b33 | 384 | 512 |
| 1 | ibm-granite/granite-embedding-small-english-r2 | 2ab6fa8ea2d674564defd37171ae19079b864b33 | 384 | 2,048 |
| 2 | Alibaba-NLP/gte-modernbert-base | e7f32e3c00f91d699e8c43b53106206bcc72bb22 | 768 | 512 |
| 3 | Alibaba-NLP/gte-modernbert-base | e7f32e3c00f91d699e8c43b53106206bcc72bb22 | 768 | 2,048 |

Vector: final hidden state of the first token (CLS, index 0), then L2
normalisation to unit length; float32; no query or document prefix. Both
pooling files request CLS pooling. The tokenizer is the model's own tokenizer,
special tokens included; token budgets are 512 and 2,048 and overlong inputs
are cut at the end. No stemming, no lower-casing, no BM25 tokens, no
different query/document instructions. Only natural cleaned text is given.

## 3. Text states and queries (D3, D5)

Cleaning version `r2a-bm25-clean-v1`: the existing R2a `Tokenizer.clean`
(remove HTML comments, issue references and GitHub issue/PR links by
replacement with a space), then trim leading/trailing whitespace. It does
not lowercase or stem.

A document text is `(clean(title) + "\n" + clean(body)).strip()`: cleaned
title, one newline, cleaned body; an empty/missing body leaves the title
alone, and an empty title does not introduce a leading newline after trim.
An empty cleaned text has no vector and is never returned.

A text state exists for each issue at every distinct `valid_from` timestamp
of its title/body versions. At a timestamp, use the latest title version and
body version with `valid_from <= timestamp` (gaps and None are empty). This
gives **33,141 raw state slots** and **32,921 distinct non-empty historical
document texts**, matching the Manager's pilot count (which did not include
the snapshot-only current texts below). State-at-query-time for dense
Replay is the R2a BM25 Replay state: latest version with `valid_from` strictly
before the query issue's `created_at`. Snapshot uses the current issue title
and body for candidates filtered by `created_at < query.created_at`.
In addition, for **33 issues (30 ruff, 3 uv)** the current document text is
not any historical state. Snapshot needs those current texts; one is a
correct answer. Add `snapshot_document_text(issue)` for every issue, then
there are **32,954 distinct non-empty document texts** (32,921 historical +
33 current-only).

Query texts use the creation state of the query issue, never its current
title/body:
- `title`: cleaned creation title;
- `title_body`: the same document composition from creation title/body,
  only for queries whose eligible forms contain `title_body`;
- long errors: the text of each of the same 35 `LongErrorQuery` records from
  R2a (patterns/selection unchanged), with the same cleaning applied.

Distinct query texts: 439 title, 436 title_body, 35 long errors; union 910.
440 of them already occur in the document text set; the all-text universe is
**33,424 distinct non-empty texts** (32,954 documents + 470 query-only
texts). There are no empty query texts in the frozen data. If one were empty
it would have no vector, return no results and count as a miss.

Every distinct text gets one vector per index. Equal texts share the
computation but each issue keeps its own issue number/identity and rank.
A text whose model token count is at most 512 tokens has the same vector in
the 512 and 2,048 indices; it is computed once and the vector is reused for
the 2,048 index. Budgets are otherwise separate indices.

## 4. Files, keys, manifests and resumability (D5)

Index directory: `data/embeddings/<index key>/`. The index key is the SHA-256
of canonical JSON (sorted keys, compact separators) of:

`model`, `revision`, the six relative model-file SHA-256 values, `budget`,
`cleaning_version`, `pooling` (`cls`), `normalisation` (`l2`), `number_type`
(`float32`), `text_digest` (`sha256-utf8-v1`) and `schema`
(`issuesense-dense-index-v1`). It also has a fixed `dimensions` field in the
config. A manifest is only written after all entries are complete. During a
build a BUILDING marker plus chunk files permit resume; on resume completed
digests are skipped and only missing texts are embedded. Chunks are written
atomically and the final `vectors.npy` (float32, shape count×dimension) is
assembled in manifest digest order. The vector file SHA-256, text digests in
row order, text/vector counts, dimensions and full key config are in
`manifest.json`. Loading verifies the schema, index key, config, dimensions,
shape, counts, text-digest uniqueness/order and the vector file SHA-256; it
refuses anything that does not fit. A digest is SHA-256 of the UTF-8 text.

The build records token-length P50, P90, P95, maximum, the share of texts
cut by each budget, time, peak memory, storage and the device for each dense
setting. The DB rows use `embedding_index.index_key` as the same key,
`config` as the index config, `dimensions`, `content_fingerprint` equal to
the dev-v1 repository fingerprint, `issue_count` equal to the number of
issue vectors present and `status` ready only after all rows are written.
`issue_embedding.text_digest` is the same text digest. `issue_embedding` has
one vector per non-empty current document per issue and index; equal vectors
may repeat where equal texts occur on different issues. Empty texts get no
row. No rows exist for any other table.

## 4b. Device pilot (D4; not a retrieval score)

The pilot is strictly a numerical-agreement and planning check; it never
replaces the full vector run and is not used as an evaluation result.

- Start from the corrected 32,954 distinct document texts (historical and
  snapshot-only current) sorted lexicographically,
  tokenize them without truncation, and form groups ≤128, 129–512,
  513–2,048 and >2,048 tokens. Use one `random.Random(20261224)` and take
  50 texts from each group in that order (the Manager's pilot method).
  This 200-text sample is from both repositories together.
- Compare MPS and CPU vectors for all 200 texts at the 2,048-token budget:
  every text must have cosine ≥0.999; report the smallest value. Compare a
  text alone with its value in a padded batch (batch size selected from the
  pilot; 200 texts at 2,048) and require cosine ≥0.9999; report the
  smallest. If either check fails, use CPU.
- Ranking agreement: sample 2,000 distinct document texts with a fresh
  `random.Random(20261224)` from the sorted document-text set. Separately
  sample 100 title queries with a fresh `random.Random(20261224)` from the
  sorted query keys. Add all their correct answers: every member of
  `earlier_cluster_members`, using its document text at query time
  (Replay state strictly before the query issue's `created_at`). Build the
  union of these document texts (deduplicated). For each of the 100 title
  queries, rank that complete union by cosine on CPU and MPS at both 512
  and 2,048, rounded to 6 decimals with lexicographically lower text
  digest as the deterministic tie break (documents here are texts, not
  issue numbers).
  Compare the top-10 ordered lists and report changed lists separately
  from small score differences. Also report the ten queries whose adjacent
  top-10 scores have the smallest absolute gap (closest neighbours), with
  their gap and whether their top-10 changed. This is a device check only:
  it applies no time/candidate filter and is not entered in any results.
- Record loading time, device, number type, batch sizes, texts/second by
  token-length group and budget for each setting, peak memory, expected
  full-run time (using [512-only and extra >512 at 2,048] reuse) and
  storage. Continue without asking only if the expected total is ≤3 hours;
  otherwise stop and ask.

## 5. Dense ranking (D6)

Exact cosine on the L2-normalised float32 vectors (equivalently their dot
product), over the allowed candidate issues with a non-empty vector. No
approximate index. Scores are numpy-rounded to 6 decimals, highest first;
ties go to the lower issue number. All candidate issues with a vector are
eligible (there is no `>0` threshold). If a candidate has non-empty text but
no vector, the index is invalid and scoring fails with `incompatible`; it is
not silently skipped. An empty query returns an empty result and is a miss.

Replay uses exactly the BM25 Replay candidates and per-issue text state at
the query time; Snapshot uses current text. Candidate filter in both modes
is issue `created_at < query_issue.created_at`. Query form controls the query
text only, not the candidate documents.

Snapshot is also scored through pgvector exact cosine distance (`<=>`,
distance = 1 − cosine, similarity = 1 − distance) over the same candidate
set and vectors. Before rounding, pgvector similarity must be within
0.000001 of the file-based value. The order must be the same except between
issues whose file-based scores differ by less than 0.000002; list every such
case separately. pgvector is a checked alternative snapshot implementation
only.

## 6. Hybrid (D7)

Reciprocal Rank Fusion: `score = sum over both lists of 1 / (k + rank)`,
ranks starting at 1. `k` is 20 or 60; each list is truncated at depth 50 or
100. The BM25 component is the R2a1 BM25 ranking (only issues with score
above 0 in the BM25 list); the dense component is the exact dense ranking.
An issue missing from a list contributes 0 from that list. The union of the
two truncated lists is considered. Sort by summed score descending, ties to
the lower issue number. No extra weights are used.

The 16 hybrid settings are ordered: dense setting outer (0,1,2,3), then k
(20,60), then depth (50,100) inner. A hybrid is evaluated with the same
mode, query form, candidates, query text and text states as the components.

## 7. Selection without leak (D8)

For a repository being scored, **all** selection evidence comes from the
other repository only; no answer label from the scored repository is used.
For that other repository, by Replay/title highest Hit@5, then higher
MRR@10, then lower list index:

1. Choose BM25 alone from the 72 R2a1 settings (`chosen_bm25`).
2. Choose the dense-only system from the 4 dense settings (`chosen_dense`).
3. Fix BM25 at `chosen_bm25`; choose the hybrid from all 16
   dense×k×depth settings (`chosen_hybrid`). Its dense setting may differ
   from step 2. No joint grid over 72 BM25 settings is used.

When scoring a target repository, use the other repository's choices for
BM25, dense and hybrid. In particular a hybrid evaluated on a target always
uses the BM25 setting chosen on the other repository (not its own BM25
choice). The required leakage tests use invented cases where the two
repositories choose different BM25 settings and where flipping one
repository's labels changes no choice used to score that repository.

After the cross-scored estimates, choose one final setting per system on
both repositories together, by the same Replay/title Hit@5→MRR@10→list-order
rule: final BM25 is the frozen r2a1 final setting 60 (read from
`eval/final-setting-r2a1.json`); final dense is the best of the 4 dense
settings (pooled outcomes over both repositories); final hybrid is the best
of the 16 dense×k×depth settings with BM25 fixed at 60. These final systems
are frozen in `eval/final-settings-r2b.json` and are the systems that could
ship. Scores computed with these final settings on the same data are
in-sample and must be labelled optimistic; only long errors and speed use
these final settings on both sides as stated in D11.

## 8. Results (D9)

All systems report every R2a metric: Hit@1/3/5/10, MRR@10, direct Hit@5 for
both modes (Replay, Snapshot), both query forms (title, title_body), each
repository, pooled and equal-weight average, with the same 10,000-sample
cluster bootstrap (seed 20261224). All predefined experiments are reported,
including unfavourable ones. All are exploratory except the two main
comparisons.

- **Main:** cross-scored hybrid minus cross-scored BM25, Replay/title Hit@5,
  with paired clustered 95% interval. **Second:** cross-scored dense minus
  cross-scored BM25, same metric. Cross-scored means the setting selected on
  the other repository for each side of the comparison. Differences are new
  minus BM25.
- **Fixed hybrid k=60, depth=100:** hold k/depth fixed; on the other
  repository choose only the dense setting among these four hybrids (the
  BM25 component remains the BM25 setting selected on that other repository).
  Score cross-scored and compare with cross-scored BM25, BM25 setting 60
  fixed, and R0 fixed. Also give one descriptive table with all four dense
  settings at k=60/depth=100. The final dense setting is not used for this
  selection.
- **Fixed comparisons:** final hybrid and final dense systems against BM25
  setting 60 fixed and against R0 fixed. If a configuration repeats, say so
  and count it once.
- **Sensitivity:** repeat the two main comparisons without the largest
  query cluster and with the first (lowest-number) query per cluster. Report
  the same pooled/per-repository/average difference intervals and counts.
- **Long errors:** the same 35 long-error queries with final BM25, final
  dense, and final hybrid settings (both modes/form block) and exact
  unfiltered BM25 R2a1 counts for comparison.
- **Queries by outcome:** for the primary cross-scored comparison
  (Replay/title), classify each query by which systems (BM25, dense,
  hybrid) put the query's first correct answer in top 5. Report counts and
  issue numbers for only BM25, only dense, only hybrid, every non-empty
  combination, and none. No issue text, only repository/number.
- **Changes in rank:** for cross-scored dense and hybrid versus cross-scored
  BM25 on Replay/title, table from BM25 rank bins 1, 2–3, 4–5, 6–10, >10/none
  to the new rank; include counts and note if Hit@1 or MRR@10 falls clearly.
- **Reference-answer length (descriptive; no rule change):** for every
  query choose the direct target if it is earlier, otherwise the
  lowest-numbered earlier cluster member. Its length is the full (not
  truncated) token count of its document text at query time, using that
  model's own tokenizer, including special tokens. Group by ≤512,
  513–2,048 and >2,048 tokens. Report query count, how often that reference
  answer is in top 5, and MRR@10 for BM25 (cross-scored), each of the four
  dense settings, and the chosen (cross-scored) hybrid. For each model report
  queries won and lost by budget 2,048 against budget 512 for both the
  513–2,048 group and the over-2,048 group; say whether the longer budget
  finds answers the shorter budget cuts off. Do not run a 8,192-token budget;
  if the numbers suggest it, say so only in the report.

Fixed-comparison and final systems use the same query/outcome pairing for
paired differences. Every reported interval is a 95% percentile interval
over 10,000 shared cluster-bootstrap resamples (two repositories, seed
20261224); intervals do not include uncertainty from selecting settings.
The two repositories belong to the same organization and are not
independent outside samples.

## 9. Speed and shipping check (D10, D11)

Speed is measured after models and indices are loaded, with no other heavy
work running: complete path from query text (and its model tokenization) to
ten finished system results over all 439 title queries for the final
systems — BM25, final dense and final hybrid — for both repositories.
Report median and p95 per system, with CPU and, if used, MPS separately;
report model/index loading time and peak memory separately. Warmup queries
are excluded. The same machinery is used for all measurements and no
quality-affecting shortcut is taken.

The shipping check is a script that prints every condition with exact
numbers and PASS/FAIL/BLOCKED. Both sides of the normal checks are
cross-scored: dense/hybrid use the settings selected on the other
repository and BM25 is the exact unrounded protocol-r2a1 baseline. Only
long errors and speed use final settings on both sides. Conditions, with no
changed limit:

1. Replay Hit@5 pooled ≥ BM25 + 0.03; per-repository uv and ruff must not be
   lower than BM25.
2. Snapshot Hit@5 ≥ BM25 − 0.02.
3. Replay MRR@10 ≥ BM25 − 0.01.
4. Long-error top-5 hit count ≥ BM25 top-5 hit count − 2 (final settings).
5. p95 < 500 ms for the system on the measured final runtime device, and
   building the index twice gives the same ranking.

If both dense and hybrid pass and their pooled Replay/title Hit@5 gains are
within 1 percentage point, the simpler system wins in the order BM25, dense,
hybrid. If none passes, BM25 stays. This is a complete result; no limit is
changed and no alternative search for a win is performed.
