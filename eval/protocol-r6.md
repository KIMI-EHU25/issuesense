# IssueSense R6 — DRAFT protocol (NOT APPROVED)

**STATUS: DRAFT ONLY. NOT APPROVED. No playwright, vite or pydantic data have
been fetched and no R6 score exists.** Manager and Advisor decide whether this
draft becomes the real protocol. No R6 step begins until both approve the
final text and freeze record below.

## 1. Fixed inputs

- **Repositories, one corpus:** `microsoft/playwright`, `vitejs/vite`,
  `pydantic/pydantic`. uv and ruff are development data only; no other
  repository enters R6. There is one ingest snapshot and one evaluation run.
- **Corpus time:** the UTC `extracted_at` written in the committed R6 dataset
  is the instant at which that one complete ingest snapshot is frozen. Include
  all issues, issue text versions and current duplicate-link rows present at
  that time. The dataset stores seconds and timezone, per-repository
  fingerprints and all row/exclusion counts. No later refresh enters. The
  data freeze happens before any R6 ranking is run (§6).
- **Code:** the exact `integration-beta` commit recorded in the approval/freeze
  record, together with the SHA-256 of this protocol and the data freeze. That
  commit contains the R6 dataset builder and scorer, and both have reproduced
  the known development results on uv and ruff in a rehearsal (the commit is
  written here after the rehearsal). No code, setting or rule changes after
  that record except through the defect rule in §8.
- **Models (frozen, offline):** exactly those in `eval/r2b-models.json`; all
  six pinned file sizes/SHA-256 values, revisions and library versions are
  recorded there and rechecked before loading (`local_files_only=True`,
  `trust_remote_code=False`, float32, no training or prompt instructions).
  - granite `ibm-granite/granite-embedding-small-english-r2`, revision
    `2ab6fa8ea2d674564defd37171ae19079b864b33`, 384 dimensions, 2048-token
    budget, Apache-2.0;
  - gte `Alibaba-NLP/gte-modernbert-base`, revision
    `e7f32e3c00f91d699e8c43b53106206bcc72bb22`, 768 dimensions, 2048-token
    budget, Apache-2.0.
- **Settings (read from `eval/final-settings-r2b.json`; no R6 selection):**
  - **R0:** BM25 setting 0, tokenizer A, `title_body` weight 1, k1=1.2,
    b=0.75; config hash
    `33bc43af98c5109ebea9d82ff34cceda2cccc0698684eca627d3638d9a1bc5d3`.
  - **BM25 60:** tokenizer B2, `title_body` weight 4, k1=1.6, b=0.75;
    config hash
    `543ce79cca2aada6b5f53a4085f9bd1f2ab575cc4b2ee6b41ee36f1319907fda`.
  - **Dense 1:** granite 2048, 384 dimensions; index key
    `10ff28ac2f316a0117fce04814412b3d257eae99881f0a51f62c806c3bd52389`.
  - **Hybrid 13 (the only hybrid reported):** dense 3 = gte 2048, 768
    dimensions, with BM25 60; RRF k=20, depth=100; config hash
    `7b507b507c31d18a5e468fdd5c3eb6c79c71ce645adf34313f2772ddd1468abd`.
    Ranks and sums use the shared R2c rule in §3.
  These four systems are fixed in advance for all three repositories. **No
  setting is chosen per repository and no other setting is run for R6.**

## 2. What R6 is — and what R2b remains

R2b's main comparison was **cross-scored hybrid minus cross-scored BM25**,
Replay/title Hit@5. That result, its selection and all its files remain in the
record unchanged. R6 does not reopen or replace that analysis. It is a new,
separately frozen, one-shot confirmation of the **single system chosen for
release** (dense 1) against the frozen BM25 baseline, on three repositories
not used to choose the system. The comparisons and decision rule in §4 were
fixed before any R6 data were fetched. R6 chooses no model, setting, threshold
or per-repository variant; it can only confirm whether dense stays the release
default under the pre-written rule.

## 3. Exact text, scoring and truth rules (same as dev-v1/R2b)

### 3.1 Clean text and tokenizer B2

`r2a-bm25-clean-v1` replaces HTML comments and GitHub issue/PR links and
`#123` references with a single space; else text is unchanged. The cleaner
does not lowercase or stem. Document text is
`(clean(title) + "\n" + clean(body)).strip()`: an empty/missing body leaves
just the title, an empty title does not add a leading newline, and empty text
has no vector and is never returned. Query text is the **creation** version
from `issue_text_version`: `title` uses the cleaned creation title;
`title_body` uses the same title-newline-body composition and exists only
when `title_body` is in `eligible_forms` (a creation-body gap makes it
ineligible and is counted).

Tokenizer B2 is exactly the R2a1 B2 rule: it starts from tokenizer A —
HTML comment/link cleaning, whole-word expression
`[A-Za-z0-9_][A-Za-z0-9_.\-]*`, strip leading/trailing `.-`, lowercase each
word and apply PyStemmer English to the whole word — and always keeps the
whole word. Unless the word starts with `\d+\.\d` or `[vV]\d`, it also adds
the lower-cased+stemmed pieces split at `.`, `_`, `-`, before the last capital
of a capital run followed by lowercase and between lowercase–uppercase
boundaries (no split next to a digit). If no split produces more than one
part, nothing is added. These are the frozen R2a1 rules; no stop-word list is
added. `title_body` title weight multiplies only title term counts before
body term counts; weighted document length is the length used in BM25.

BM25 uses the Lucene formula on distinct query terms:
`idf(t)=ln(1+(N-df(t)+0.5)/(df(t)+0.5))` and
`score(d,q)=Σ idf(t)*tf(t,d)/(tf(t,d)+k1*(1-b+b*len(d)/avg_len))`.
Replay `N`, `df` and average length come only from documents existing strictly
before the query with the text they had then; Snapshot uses the current
bm25s 0.3.17 index statistics from the whole repository, then applies the
candidate filter. Scores are rounded to **4 decimals**, sort descending,
issues whose rounded score is 0 are omitted, and equal scores tie to lower
issue number. A repeated query term counts once. No threshold is added.

### 3.2 Dense and hybrid ranking

Dense input is the composed cleaned text, the model's own tokenizer with
special tokens, no prefix and no lowercase/stemming/task instruction. Input
longer than **2048 tokens** is cut at the end; batching/padding does not
change text. The vector is the last hidden state of first token (CLS), L2
normalised, float32. Exact cosine is the float64 dot product over candidate
issues with a vector; **round scores to 6 decimals**, sort descending, ties to
lower issue number. There is no similarity threshold. Any required non-empty
document text without a vector is an error (`incompatible`), never silently
skipped; an empty query returns no results and is a miss.

Hybrid 13 fuses the full dense 3 and BM25 60 lists: `score = Σ 1/(k+rank)`
with **1-based** ranks, k=20, each list truncated at depth 100. An issue
missing from a list contributes zero; the candidate is the union of the two
truncated lists. **Round the summed score to 12 decimals before sorting**;
equal rounded sums tie to lower issue number. No extra weight is used.

### 3.3 Historical times, candidates, links and ground truth

- **Query time is the query issue's `created_at`**. Candidates are stored
  issues of the same repository with `created_at < query.created_at` (equal
  times excluded; open and closed count equally). The query issue is not a
  candidate. For Snapshot use current issue title/body; for Replay use for
  each field the latest `(valid_from, sequence)` version with
  `valid_from < query.created_at`. Same-second edits do not count; a gap
  version is an empty field; a later version is never used; with no earlier
  version the field is empty. The 100-edit-cap rows use the last known
  version before the query, with no extrapolation.
- **Ground truth is the duplicate-link snapshot at the corpus freeze**, not
  a time-travel reconstruction of links. Start from duplicate_link rows with
  `is_current=true` whose target is a stored issue in the same repository;
  usable only when the canonical node resolves to that repository and its
  number matches the stored target. Exclude and count by reason exactly as
  dev-v1: non-current, current missing target, current non-issue target,
  current other-repository target, current target not stored/mismatched.
  Usable links are undirected edges; a cluster is a connected component
  (cycles allowed, union-find). Cluster keys are `(repository, cluster_id)`.
  A **query is the source of a usable edge whose cluster has at least one
  member created strictly earlier**; all earlier cluster members are correct
  answers. The direct target is the source's current canonical number;
  "earlier direct target" means that target's creation time is strictly
  earlier. The answer key never enters ranking; it is applied only after a
  ranked list exists.
- **Exclusions counted, not silently dropped:** all link-accounting reasons
  above; link sources without an earlier member (not eligible queries);
  `title_body` ineligibility where the creation body is a gap; and any query
  whose relevant cleaned query token list is empty (it stays in that form's
  denominator and is a miss). No title is removed for length. There are no
  other exclusions; counts are reported per repository and pooled. The
  numbers of eligible queries, clusters and unique query texts are reported
  before scoring.

## 4. Confirmatory comparisons and fixed decision rule

The four fixed systems are reported: **R0, BM25 60, dense 1, hybrid 13**.
The only confirmatory questions are:

1. **Primary:** dense 1 minus BM25 60, **Hit@5**, Historical **Replay**,
   **title** queries, pooled over the three repositories.
2. **Secondary:** the same system contrast and metric with **title plus body**
   queries, pooled over the three repositories.

All other results are **information only**, reported together regardless of
direction: hybrid, R0, Hit@1/3/5/10, MRR@10, direct Hit@5, Snapshot, both
modes and both query forms, every repository and pooled and average scope,
long errors if there are enough, sensitivity, query outcome wins/losses,
answer/query lengths and speed. GitHub search is not part of this run; a later
reference under `eval/protocol-github.md` never affects the decision.
Long-error patterns are the frozen R2a
patterns; if fewer than **20** eligible long-error queries exist, report only
their count/issue numbers and make no hit-rate claim; at 20 or more, report
their Hit@5 with the same systems.

Descriptive reports include: per repository, pooled (query-count weighted)
and the unweighted average of repositories; number of eligible queries and
clusters; full length distributions of the cleaned title and title+body
queries and of the reference correct answer's document text (untruncated
granite tokenizer token count including special tokens; report n, mean, P50,
P90, P95, max and the ≤512, 513–2048, >2048 bins). The reference correct
answer is the direct target if earlier, otherwise the lowest-numbered earlier
cluster member. "Wins" are queries where dense has Hit@5=1 and BM25 has
Hit@5=0 under the primary contrast; "losses" are the reverse. Report counts
and repository/issue numbers only, no text. No other contrast can become
confirmatory after seeing results.

**Decision rule — fixed now, before R6 data:** let `d` be the pooled
dense-minus-BM25 primary Hit@5 difference and `d_r` its value in each of the
three repositories (unrounded proportions; −0.03 means exactly 3 percentage
points worse).
Check in this order; exactly one line applies.

1. `d <= 0`: **BM25 becomes the default.**
2. `d > 0` and no repository has `d_r < -0.03`: **dense stays the default.**
3. `d > 0` and two or three repositories have `d_r < -0.03`: **BM25 becomes
   the default.**
4. `d > 0` and exactly one repository has `d_r < -0.03`: the Advisor and the
   Product Owner decide after all numbers are published.

A repository has about 100 queries, so 3 points are about three queries. In a
simulation with the uv and ruff outcomes (`d` about +5 points), line 4 applies
in about 9% of runs and BM25 becomes the default in about 4%; with a true gain
of half a point they apply in about 14% and 46%.
This rule uses the fixed point estimates only; the intervals are reported
with them. There is no tuning, no alternative metric or subset, and no
setting chosen on these data. The default itself is the only decision it
changes (dense to BM25 under line 1 or 3); the frozen settings are not changed.

**If a 95% interval includes zero:** report exactly that the interval
includes zero, that R6 shows no clear difference at that prespecified
contrast, and that it does not prove equivalence (both directions remain in
the interval). If line 2 applies, state plainly that dense stays the default
by the pre-written point rule and do **not** claim statistical superiority. If
line 1 or 3 applies, state that BM25 becomes the default by the rule. No retry
or reanalysis follows from the interval; no selection on R6 is permitted.

**Known limit, stated with every result:** the encoders were trained by others
on public data. Whether issues of these three repositories were part of it is
unknown. BM25 cannot have this advantage.

## 5. Statistics and reporting

- **Bootstrap (as before):** 10,000 cluster resamples, seed **20261224**,
  95% percentile intervals from the 2.5th/97.5th percentiles; resample whole
  query clusters with replacement inside each repository; include all
  queries of a selected cluster; use the same draw counts for both paired
  systems. Pooled intervals weight by sampled query counts; the average
  interval is the mean of the three repository replicate means. Cluster keys
  include repository. Intervals do not include setting-selection uncertainty;
  the repositories are not a random sample beyond these three. Report every
  interval, including unfavourable ones and all exploratory panels.
- **One query per cluster:** the prespecified sensitivity keeps only the
  lowest-numbered eligible query in each cluster and repeats the primary
  contrast with a fresh 10,000 cluster bootstrap using the same seed. Also
  report the earlier prespecified sensitivity removing the largest cluster
  (largest eligible-query count; ties repository then cluster id). These are
  information only and do not change the decision.
- Report per repository, pooled, and unweighted average for primary and
  secondary, every Hit@K/MRR panel, both modes and forms; number of queries
  and clusters; wins/losses (issue numbers only). Report all exclusions with
  counts and reasons. No text, titles, bodies or query text are written to
  logs or result files.
- **Speed on a CPU without GPU:** after all indices/models are loaded, with
  no other heavy work, measure a complete query-to-top-10 path on **CPU**
  (`ISSUESENSE_DENSE_DEVICE=cpu`; no GPU required) on a CPU-only Linux
  environment. One warm-up is excluded; measure all eligible title queries
  for dense 1, BM25 60 and hybrid 13 per repository. Report query count,
  median and p95 per system/repository, model/index load time, peak RSS, and
  device/CPU description. Do not use MPS timings for this R6 CPU speed row;
  no quality-affecting shortcut is allowed. This is informational.

**Expected size (planning only).** R0 counted 112 playwright, 103 vite and
100 pydantic usable pairs, about **315** queries before the R6 exclusion
counts (actual counts are reported, not adjusted). Under the R0-style 35%
system disagreement, n≈315 gives roughly **84% power for a 10-point** paired
Hit@5 difference and **52% for 7 points**; a typical approximate 95% interval
is ±6.5 points and cluster resampling can widen it. So only differences around
7–10 points are likely to be shown clearly; smaller true differences may be
missed. This is a planning calculation, not a guarantee or a promise of a
particular interval.

## 6. Order of steps — no score before the data freeze

1. Manager and Advisor approve the final draft and record the code commit,
   protocol SHA-256, models, settings, data rules, decision rule and corpus
   time policy. No R6 repository is fetched before this.
2. One ingest snapshot of the three repositories reads full issue, version
   and current duplicate-link data at the corpus time. Verify row counts,
   fingerprints, link accounting and exclusions only. Do not read rankings
   or compute Hit/MRR. If a defect prevents a valid complete corpus, stop and
   fix before proceeding.
3. Build and write the numbers-only R6 dataset: repository, issue number,
   timestamps, cluster id and members, earlier members, direct target,
   eligible forms, query texts/digests (or permitted text-free references),
   fingerprints, corpus time and all exclusions. Commit its hashes and the
   freeze record. Recompute and compare every fingerprint; refuse to score if
   anything differs. **This is the data freeze; no score has been seen.**
4. In a fresh process run the one R6 evaluation pass with exactly these four
   systems and the two prespecified comparisons. Do not read any ranking
   outcome, interim comparison or per-query result until the pass is
   complete; no peeking, early stopping, retry or alternative run. Run the
   predeclared reporting panels from the same frozen outputs.
5. Publish all results (including unfavourable, ties and exclusions), the
   decision required by §4, the reasons and both checked intervals. Stop. No
   R6 data are reused for tuning or setting choice.

## 7. Outputs

After an approved run (git-ignored): `runs/r6/results.json`,
`runs/r6/per-query.jsonl` and a report clear about unfavourable results.
Per-query rows contain repository/number, mode, query form, eligible forms,
first-correct rank, direct-target rank, top-10 issue numbers and config hash —
no text. Report all exclusions and the numbers-only dataset; this draft
becomes the committed real protocol only after approval. No GitHub search is
part of this draft.

## 8. Defect rule — first result kept, reason written, at most one repeat

If a defect is found after the first scoring pass — wrong data freeze,
fingerprint, ranking/metric bug, or unresolved contradiction — **stop**. The
**first result is kept unchanged** in the record (never edited, deleted or
silently replaced); write the defect, affected step, what was already visible
and the reason in a dated deviation note. A partial run is not a result and
is never interpreted. After a regression test and a corrected commit, the
Manager/Advisor may authorize **exactly one repeat** of the whole frozen
query set from the same frozen data; record both the first and repeat
outputs and the code commits. The repeat is labelled repeat-1 and is reported
next to the first result; neither is hidden. If a fix would require changing
a rule, setting, query list, ground truth or candidate filter after a score
was seen, R6 stops: no revised claim is made. No defective result is
substituted as if no defect occurred.

## 9. Draft note

This is a proposal for Manager and Advisor review, not an active protocol. No
playwright, vite or pydantic data, query or label has been accessed to write
it; the R0 pair counts and planning power above are the only planning
numbers. Any change after review must be recorded before the data freeze,
with the final approval record, code commit and corpus time.
