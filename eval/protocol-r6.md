# IssueSense R6 — DRAFT protocol (NOT APPROVED)

**STATUS: DRAFT ONLY. NOT APPROVED. No playwright, vite or pydantic data have
been fetched, and no R6 score exists.** Manager and Advisor review this draft
against `R2C_WORKER_ASSIGNMENT.md`; no R6 step begins until both approve a
real protocol and its freeze record. The repository names below are the only
R6 repositories; no other data are used.

## 1. Frozen inputs

- **Repositories (three, one corpus):** `microsoft/playwright`, `vitejs/vite`,
  `pydantic/pydantic`. uv and ruff are development data and do not enter R6.
- **Code:** the approved R2c evaluation code at the commit recorded by the
  Manager when this draft is approved. This draft was written against the
  candidate code commit `8263600` (a docs-only clarification may follow); the
  exact code commit and protocol file hash are copied into the R6 freeze
  record before any R6 query is run. No code change happens after that record
  except through the defect rule in §7.
- **Corpus time:** R6 uses one ingest snapshot. Its UTC `extracted_at`,
  per-repository frozen fingerprints and all row counts are written into the
  committed R6 dataset before any ranking is run. That timestamp is the corpus
  time; it is never silently refreshed. The R0 estimate is about 315 queries
  across the three repositories; the actual count and every exclusion are
  reported without adjusting the rule.
- **Models:** `eval/r2b-models.json` freezes both revisions and all six file
  SHA-256/size entries:
  - granite `ibm-granite/granite-embedding-small-english-r2`,
    revision `2ab6fa8ea2d674564defd37171ae19079b864b33`, 384 dimensions,
    2048-token budget, Apache-2.0;
  - gte `Alibaba-NLP/gte-modernbert-base`,
    revision `e7f32e3c00f91d699e8c43b53106206bcc72bb22`, 768 dimensions,
    2048-token budget, Apache-2.0.
  The model files, cleaning version, pooling, normalisation and dense config
  hashes are exactly those embedded in `eval/final-settings-r2b.json` and
  `runs/r2b/results.json`. All models load offline after size+SHA-256
  verification; no re-training or model search happens.
- **Settings (from `eval/final-settings-r2b.json`, not chosen on R6):**
  - **R0:** BM25 setting 0: tokenizer A, title+body weight 1, k1=1.2,
    b=0.75; config hash
    `33bc43af98c5109ebea9d82ff34cceda2cccc0698684eca627d3638d9a1bc5d3`.
  - **BM25 60:** tokenizer B2, title+body weight 4, k1=1.6, b=0.75; config
    hash `543ce79cca2aada6b5f53a4085f9bd1f2ab575cc4b2ee6b41ee36f1319907fda`.
  - **Dense 1:** granite, 2048-token budget, 384 dimensions; index key
    `10ff28ac2f316a0117fce04814412b3d257eae99881f0a51f62c806c3bd52389`.
  - **Hybrid 13:** dense 3 (gte, 2048-token budget, 768 dimensions) with
    BM25 60, RRF k=20, depth=100, config hash
    `7b507b507c31d18a5e468fdd5c3eb6c79c71ce645adf34313f2772ddd1468abd`.
    RRF uses the shared rounded (12-decimal) sum ordering with 1-based ranks.
  These are the four R6 systems. No setting is selected, tuned, compared or
  replaced on R6 data. Other settings are not run for R6.

## 2. Data rules (identical to dev-v1)

- Use duplicate links with `is_current = true` whose canonical target is a
  stored issue in the same repository and whose number agrees with that
  target. All other links are excluded and counted by reason (non-current,
  missing/non-issue target, other repository, target not stored/mismatch).
- Usable links are undirected edges. A cluster is a connected component
  (cycles allowed; union-find). A query is the source of a usable link when
  its cluster has at least one member created strictly earlier. All earlier
  cluster members are correct answers. The direct target is the source's
  current canonical number; "earlier direct target" requires strict earlier
  creation time.
- Candidates are stored issues in the **same repository** with
  `created_at < query.created_at`. Equal timestamps and self are excluded. Open
  and closed issues both count. The query's answer key never enters ranking.
- Query text is the creation version from `issue_text_version`: title (primary
  form), and title plus body (secondary form, excluded where that creation
  body version is a gap). A query empty after cleaning stays in its eligible
  denominator and counts as a miss; no title is dropped for length. The same
  exclusions and counts (per repository and in total) are reported.
- Historical Replay (primary): every candidate uses the text valid strictly
  before the query created time (latest `(valid_from, sequence)` with
  `valid_from < query.created_at`); same-time edits do not count; a gap makes
  that field empty and later text is never used. Current Snapshot (secondary):
  current candidate title/body and whole-repository statistics with the same
  created-at candidate filter. No history or answer key is available to the
  ranking code.
- All evaluation text is untrusted and is never written into logs, reports or
  result files. Outputs contain numbers, ranks, hashes, fingerprints and issue
  numbers only.

## 3. Comparisons

Four systems are reported together: **R0**, **BM25 60**, **dense 1**, and
**hybrid 13**. The primary and secondary comparisons are the only
confirmatory questions:

1. **Primary:** dense 1 minus BM25 60, **Hit@5**, Historical **Replay**,
   **title queries**, pooled over the three repositories.
2. **Secondary:** the same contrast with **title plus body** queries.

Hit@5 and paired differences are computed from the same query outcome pair.
Every other metric (Hit@1/3/5/10, MRR@10, direct-target Hit@5), mode (Replay,
Snapshot), query form, repository, pooled and equal-weight-average estimate is
reported for information only. No alternative metric, subset, repository,
query form or system becomes a win condition after a result is seen. R6 does
not select a setting or retune anything; the product decision remains with the
previously frozen Gate 1 record.

## 4. Statistics

- The same 10,000-sample cluster bootstrap, seed **20261224**, 95% percentile
  intervals, paired by query and using the same within-repository draws for
  all systems. Resample whole query clusters within each repository and weight
  pooled estimates by sampled query counts; average gives each repository
  equal weight. Cluster keys include repository. State that intervals do not
  include setting-selection uncertainty and that the three repositories are
  the frozen test population, not newly selected evidence.
- Also report per-repository, pooled and average points and intervals for the
  primary and secondary contrasts, and paired intervals for every system
  against R0 as information.
- **If a 95% interval includes zero:** report that R6 does not show a clear
  difference at that prespecified contrast (the interval includes no difference
  and both directions); do not claim an improvement, do not claim equivalence,
  and do not switch setting or retry with a different metric/subset. If an
  interval excludes zero, describe the direction and size, while retaining the
  same limits: no selection on R6, no causal claim and no extrapolation.
  Report all intervals, including unfavourable ones.

**Expected precision.** R0 counted 112 playwright, 103 vite and 100 pydantic
usable pairs: about **315** queries before the same data-rule exclusions and
duplicate-cluster effects (so the final count may differ and is reported, not
adjusted). An R0-style paired simulation with 35% system disagreement gives
roughly **84% power for a 10-point gain and 52% for 7 points** at n≈315; a
7–10 point difference is therefore the scale R6 can plausibly show. For a
typical paired difference the approximate 95% interval is about ±6.5 points
(under that discordance), and cluster resampling can widen it. Smaller true
differences may be missed. This is planning information, not a guarantee.

## 5. One-run order (no score before the data are frozen)

1. Manager and Advisor approve this draft. The approval record freezes the
   code commit, the equality/rounding rule, settings and the section-2 data
   rules. No R6 repository is accessed before this approval.
2. One ingest snapshot of the three repositories is taken: full issue, text
   version and current duplicate-link data. Verify counts, fingerprints and
   link exclusion counts; do not inspect rankings. If a defect prevents a
   valid complete corpus, stop and fix before proceeding.
3. Write the numbers-only R6 dataset (repository, issue number, timestamps,
   cluster ID, earlier members, direct target, eligible forms, fingerprints,
   corpus extraction time and all exclusions). Commit the dataset and
   protocol/freeze record. Recompute fingerprints and refuse to score if they
   differ. This is the data freeze.
4. In a fresh process run the single R6 evaluation pass with exactly the four
   systems and the two prespecified comparisons. Only after the pass is
   complete are ranking outcomes read, summarised and reported. There is no
   peeking, interim hypothesis test, retry or alternative run.
5. Report everything (all metrics/modes/forms/scopes, exclusions, counts,
   intervals, sensitivity as information) and stop. No R6 data are reused for
   setting choice.

## 6. Outputs

Expected (git-ignored) R6 artifacts after the approved run:
`runs/r6/results.json`, `runs/r6/per-query.jsonl` and a report open about
unfavourable results. Per-query rows contain repository/number, mode, query
form, eligible forms, first correct rank, direct-target rank, top-10 issue
numbers and config hash — no text. Also report all R6 exclusions and the
numbers-only dataset; the existing `eval/protocol-r6.md` (this draft) becomes
the committed real protocol only after approval. No GitHub search is part of
this draft.

## 7. Defect rule

If a defect is found before the one scoring pass is complete — bad data
freeze, wrong fingerprint, a ranking/metric bug, or an unresolved
contradiction — **stop immediately**. Mark the run invalid; do not publish or
adjust partial scores and do not resume at a different metric/setting. Record
the defect, the affected step and what (if any) output was already visible in
the report. Fix the code with a regression test, record the new code commit,
and rerun the whole frozen query set from the same corpus as a new labelled
attempt only after Manager/Advisor approval. If a defect requires changing a
rule, setting or query list after any score has been seen, R6 stops: report
the stopped result and make no revised claim. No result from a defective run
enters the comparison.

## 8. Draft note

This is a proposal for Manager and Advisor review, not an active protocol. No
playwright, vite or pydantic data, query or label has been accessed to write
it; the R0 pair counts above are the only planning numbers. Any change after
review must be recorded before the data freeze, with the final approval
record, code commit and corpus time.
