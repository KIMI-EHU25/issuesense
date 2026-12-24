# IssueSense R2a evaluation protocol

Frozen before the first dev-v1 run. The evaluator implementation and its tests
preceded this protocol commit; no dev-v1 score was computed before it.

## Dataset, frozen inputs and isolation

- Dataset: `eval/datasets/dev-v1.json`. It contains only repositories,
  numbers, timestamps, fingerprints, query cluster IDs, earlier cluster
  members, direct targets and eligible query forms. It contains no issue text.
- The evaluator first recomputes the per-repository content fingerprints
  (`issue-values-v1`) and refuses to run if any stored repository fingerprint,
  issue count, text-version count or duplicate-link count differs from the
  dataset. It also refuses unknown fingerprint versions.
- dev-v1 has 439 eligible queries: 212 for `astral-sh/uv` and 227 for
  `astral-sh/ruff`. For uv, 206 have an earlier direct target and 6 qualify
  only through the cluster; 15 current-link sources have no earlier cluster
  member. uv has 141 query-bearing clusters; the largest has 9 eligible
  queries. Title queries include all 439. Title+body includes 436: the uv
  queries 12147, 19043 and 19918 are excluded because their creation-body
  version is a gap. These exclusions were fixed before any score.
- The data, schema, migration, uv content and dependency set are frozen for
  this round. No ingest or GitHub search is part of evaluation.
- All text is untrusted and is never written into evaluation outputs, logs or
  reports.

## Links and clusters

- Start from `duplicate_link` rows with `is_current = true` whose target is a
  stored issue in the same repository. A link is usable only when its
  canonical node resolves to that repository and its number matches the stored
  target. Everything else is excluded and counted by reason in the dataset
  `link_accounting`: non-current, current missing target, current non-issue
  target, current other repository, current target not stored or mismatched.
- Usable links are undirected edges. A cluster is a connected component; all
  edges are included, cycles included; union-find is used.
- A query is a source of a usable edge whose cluster has at least one member
  created strictly earlier. All earlier cluster members are correct answers.
- A direct target is the source's current canonical number. "Earlier direct
  target" means its creation time is strictly earlier than the query's.
- Cluster IDs are scoped by repository: the key is `(repository, cluster_id)`.
  The dataset also carries the repository on every query.
- Dataset-wide link accounting at freeze: uv 231 current links, 4 to another
  repository, 227 usable edges (212 eligible queries, 15 without an earlier
  member); ruff 244 current, 9 other repository, 235 usable edges (227
  eligible, 8 without an earlier member). All three missing/other/non-current
  cases are excluded from answers, never used for ranking.
- The answer key (earlier cluster members and direct target) never enters the
  ranking code. It is used only after a ranked result list exists.

## Candidate and text rules

- Candidates are stored issues of the same repository with
  `created_at < query.created_at`. Equal timestamps are excluded. Open and
  closed issues count equally.
- Query times are the query issue's `created_at`.
- The query text is the creation version from `issue_text_version`.
  Title = the original title. Title+body = original title, a newline, and the
  original body. Title+body is ineligible when the creation-body version is a
  gap; those exclusions are counted (3 in uv).
- A query whose cleaned token list is empty remains in its eligible form's
  denominator and is a miss. No title is removed for length.
- Current Snapshot uses each candidate's current `title` and current `body`
  (`NULL` body is empty), with bm25s statistics from the whole repository;
  the created-at candidate filter applies afterward.
- Historical Replay uses the version of each candidate field in force strictly
  before the query created time: the latest `(valid_from, sequence)` with
  `valid_from < query.created_at`. A version at the same second does not
  count. A gap version is an empty field, and a later text is never used. If
  no earlier version exists the field is empty. The historical 100-edit-cap
  records simply use their last known version earlier than the query; no
  special treatment and no extrapolation.
- For both modes, the query issue is never a candidate: its creation time is
  not strictly before itself.

## Tokenizers and BM25

Two named tokenizer versions are frozen:

- **A:** exactly the R0 tokenizer `toks(s, split_ident=False)`: remove HTML
  comments and GitHub issue/PR links or `#123`; match
  `[A-Za-z0-9_][A-Za-z0-9_.\-]*`; strip leading/trailing `.-`; lower-case and
  apply the PyStemmer English stem to the whole word.
- **B:** A, and additionally, unless the whole token is a version number, the
  identifier parts from the R0 part expression split at dots, underscores,
  hyphens and case changes; the whole identifier is always kept. Numeric
  version tokens (`3.12.3`, `3.12.0rc1`, `v1.2.3`) are not split.

Other numbers survive both tokenizers. A tokenized query uses its distinct
terms once for scoring; repeated query terms do not add weight.

All BM25 uses the Lucene method:

```
idf(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))
score(d, q) = sum over distinct query terms t:
              idf(t) * tf(t,d) / (tf(t,d) + k1 * (1 - b + b * length(d) / average_length))
```

Title weight `w` multiplies only the title term counts before adding body
counts; document length is the weighted token count. Title-only settings index
only title tokens with no title weighting. Current Snapshot and the search
index use bm25s 0.3.17 (Lucene method, float64); Historical Replay uses the
exact scorer over postings and statistics (N, document frequencies, total and
average length) from only the documents existing before that query, with the
text they had then. Replay state is rebuilt from events strictly before each
query. The exact scorer was checked against a freshly built bm25s index at 20
query times; score differences are at most 0.0001.

Ranking for every mode/form: round each score to 4 decimals; sort descending
by rounded score and then ascending by issue number; omit issues whose rounded
score is 0. A result list may therefore be shorter than K. Ranking does not
depend on input order.

## Metrics

For each query and query form, the rank of the first correct result is the
first rank whose issue is in earlier cluster members; the best (smallest)
rank counts when several are correct. A query with no correct returned result
has no rank and contributes zero to every Hit and to MRR.

- Hit@1, Hit@3, Hit@5, Hit@10: fraction of eligible queries whose first
  correct rank is at most K.
- MRR@10: mean of `1/rank` when the first correct rank is at most 10, else 0.
- Direct-target Hit@5: fraction of queries whose direct target is strictly
  earlier, where that direct target occurs at rank at most 5. Its denominator
  is only queries with an earlier direct target.
- Reports give each metric per repository, pooled over all eligible queries,
  and as the unweighted arithmetic mean of the two repository rates. Pooled
  uses query counts; average gives each repository equal weight.

## Setting list and selection rule

The frozen order is tokenizer outer (A, then B), then index variant
(title+body w=1, 2, 4, then title-only), then k1 (1.2, 0.9, 1.6), then b
(0.75, 0.5, 0.25). This yields exactly 72 settings; index 0 is the R0 setting
(A, title+body w=1, k1=1.2, b=0.75).

| index | tokenizer | index | k1 | b |
|---:|---|---|---:|---:|
| 0 | A | title_body(w=1) | 1.2 | 0.75 |
| 1 | A | title_body(w=1) | 1.2 | 0.5 |
| 2 | A | title_body(w=1) | 1.2 | 0.25 |
| 3 | A | title_body(w=1) | 0.9 | 0.75 |
| 4 | A | title_body(w=1) | 0.9 | 0.5 |
| 5 | A | title_body(w=1) | 0.9 | 0.25 |
| 6 | A | title_body(w=1) | 1.6 | 0.75 |
| 7 | A | title_body(w=1) | 1.6 | 0.5 |
| 8 | A | title_body(w=1) | 1.6 | 0.25 |
| 9 | A | title_body(w=2) | 1.2 | 0.75 |
| 10 | A | title_body(w=2) | 1.2 | 0.5 |
| 11 | A | title_body(w=2) | 1.2 | 0.25 |
| 12 | A | title_body(w=2) | 0.9 | 0.75 |
| 13 | A | title_body(w=2) | 0.9 | 0.5 |
| 14 | A | title_body(w=2) | 0.9 | 0.25 |
| 15 | A | title_body(w=2) | 1.6 | 0.75 |
| 16 | A | title_body(w=2) | 1.6 | 0.5 |
| 17 | A | title_body(w=2) | 1.6 | 0.25 |
| 18 | A | title_body(w=4) | 1.2 | 0.75 |
| 19 | A | title_body(w=4) | 1.2 | 0.5 |
| 20 | A | title_body(w=4) | 1.2 | 0.25 |
| 21 | A | title_body(w=4) | 0.9 | 0.75 |
| 22 | A | title_body(w=4) | 0.9 | 0.5 |
| 23 | A | title_body(w=4) | 0.9 | 0.25 |
| 24 | A | title_body(w=4) | 1.6 | 0.75 |
| 25 | A | title_body(w=4) | 1.6 | 0.5 |
| 26 | A | title_body(w=4) | 1.6 | 0.25 |
| 27 | A | title_only | 1.2 | 0.75 |
| 28 | A | title_only | 1.2 | 0.5 |
| 29 | A | title_only | 1.2 | 0.25 |
| 30 | A | title_only | 0.9 | 0.75 |
| 31 | A | title_only | 0.9 | 0.5 |
| 32 | A | title_only | 0.9 | 0.25 |
| 33 | A | title_only | 1.6 | 0.75 |
| 34 | A | title_only | 1.6 | 0.5 |
| 35 | A | title_only | 1.6 | 0.25 |
| 36 | B | title_body(w=1) | 1.2 | 0.75 |
| 37 | B | title_body(w=1) | 1.2 | 0.5 |
| 38 | B | title_body(w=1) | 1.2 | 0.25 |
| 39 | B | title_body(w=1) | 0.9 | 0.75 |
| 40 | B | title_body(w=1) | 0.9 | 0.5 |
| 41 | B | title_body(w=1) | 0.9 | 0.25 |
| 42 | B | title_body(w=1) | 1.6 | 0.75 |
| 43 | B | title_body(w=1) | 1.6 | 0.5 |
| 44 | B | title_body(w=1) | 1.6 | 0.25 |
| 45 | B | title_body(w=2) | 1.2 | 0.75 |
| 46 | B | title_body(w=2) | 1.2 | 0.5 |
| 47 | B | title_body(w=2) | 1.2 | 0.25 |
| 48 | B | title_body(w=2) | 0.9 | 0.75 |
| 49 | B | title_body(w=2) | 0.9 | 0.5 |
| 50 | B | title_body(w=2) | 0.9 | 0.25 |
| 51 | B | title_body(w=2) | 1.6 | 0.75 |
| 52 | B | title_body(w=2) | 1.6 | 0.5 |
| 53 | B | title_body(w=2) | 1.6 | 0.25 |
| 54 | B | title_body(w=4) | 1.2 | 0.75 |
| 55 | B | title_body(w=4) | 1.2 | 0.5 |
| 56 | B | title_body(w=4) | 1.2 | 0.25 |
| 57 | B | title_body(w=4) | 0.9 | 0.75 |
| 58 | B | title_body(w=4) | 0.9 | 0.5 |
| 59 | B | title_body(w=4) | 0.9 | 0.25 |
| 60 | B | title_body(w=4) | 1.6 | 0.75 |
| 61 | B | title_body(w=4) | 1.6 | 0.5 |
| 62 | B | title_body(w=4) | 1.6 | 0.25 |
| 63 | B | title_only | 1.2 | 0.75 |
| 64 | B | title_only | 1.2 | 0.5 |
| 65 | B | title_only | 1.2 | 0.25 |
| 66 | B | title_only | 0.9 | 0.75 |
| 67 | B | title_only | 0.9 | 0.5 |
| 68 | B | title_only | 0.9 | 0.25 |
| 69 | B | title_only | 1.6 | 0.75 |
| 70 | B | title_only | 1.6 | 0.5 |
| 71 | B | title_only | 1.6 | 0.25 |

Selection uses Historical Replay title queries only:

1. highest Hit@5;
2. then higher MRR@10;
3. then earlier index in this list.

For cross-scoring, select one setting on uv's own title Replay metrics and
one on ruff's own metrics. Then, for each repository, use the setting selected
on the other repository. The pooled development result uses only those held-out
scores. A final setting is separately selected on both repositories together:
pool the eligible title Replay outcomes from both repositories and apply the
same hit@5, MRR@10, index-order rule. The final setting is reported and frozen
for the long-error product check and subsequent search; it is not the
cross-scored development estimate.

## Uncertainty and sensitivity

- Bootstrap: 10,000 cluster-bootstrap samples, seed 20261224, 95% percentile
  intervals (2.5th and 97.5th percentiles). Resample whole clusters with
  replacement inside each repository (cluster key includes repository); keep
  all queries in a selected cluster. The same draw counts are used for both
  systems in a paired comparison. n=10,000 per repository. The draw plan is the
  same for every system compared on the same eligible query set.
- Every interval is a percentile bootstrap interval. Reported paired
  differences are the tuned system minus R0. Pooled intervals resample both
  repositories and weight by sampled query counts; the average interval uses
  the mean of the two repository replicate means.
- The primary comparison is cross-scored tuned BM25 versus R0, Hit@5,
  Historical Replay, title queries. The same paired comparison is reported for
  every metric, both query forms and both modes as a comparison panel; only
  the primary one is prespecified. Every other setting result, and all
  correlations across metrics, is exploratory.
- Intervals do not include uncertainty from selecting settings. uv and ruff
  belong to the same organisation and are not independent outside samples.
- Sensitivity repeats the primary Hit@5/title/Replay comparison with the same
  fixed cross-scored and R0 settings after two filters:
  1. remove the largest eligible-query cluster in the pooled dataset (largest
     count; ties broken by repository and cluster ID); and
  2. keep only the lowest-numbered eligible query in each cluster (cluster
     key includes repository).
  A fresh cluster bootstrap with the same seed and sample count is used for
  each sensitivity subset.

## Outputs and reproducibility

- `runs/r2a/results.json` contains the 72 settings, all 576 setting ×
  repository × mode × form aggregate rows, selection decisions, the
  comparison panel, primary comparison, sensitivity and exclusions.
- `runs/r2a/per-query.jsonl` contains one JSON row per evaluated setting ×
  query × mode × form with: mode, query form, setting index and config hash,
  repository, issue number, `eligible_forms` (eligibility), rank of first
  correct result (or null), top-10 issue numbers, direct-target rank and
  whether the direct target is earlier. No query text or issue text.
- Files are written in deterministic order with sorted JSON keys and no
  clock-dependent values. Running the evaluator twice with unchanged inputs
  produces identical file bytes.
- `runs/` and `data/` are git-ignored. `eval/datasets/dev-v1.json`,
  `eval/protocol-r2a.md` and code/tests are committed.
- The R0 regression script `eval/r0_regression.py` is a separate historical
  check. It reproduces the four R0 pilot Hit@5 counts (uv 202 queries: 63 title,
  54 title+body; ruff 225 queries: 80 title, 66 title+body) using the new
  tokenizer and bm25s code. It does not enter the dev-v1 setting selection or
  score.
