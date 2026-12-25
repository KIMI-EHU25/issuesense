# IssueSense R6 — protocol of the final evaluation

**STATUS: reviewed by the Advisor on 2026-12-25, amended as required, and the
reading of unrecorded text changes approved the same day. NOT FROZEN. No playwright, vite or pydantic data have been fetched and no R6 score
exists.** Nothing of R6 starts before the protocol freeze of section 6 exists.

## 1. Fixed inputs

- **Repositories, one corpus:** `microsoft/playwright`, `vitejs/vite`,
  `pydantic/pydantic`. uv and ruff are development data only; no other
  repository enters R6. There is one ingest snapshot and one evaluation run.
- **Corpus time:** The R6 corpus is a single frozen acquisition snapshot.
  Record the UTC start and completion timestamps of each repository's
  acquisition and the final UTC `extracted_at` timestamp at which the
  assembled local corpus is frozen. The final `extracted_at` value identifies
  the local freeze time and does not imply that all upstream GitHub records
  were simultaneously observed at that exact instant. Include the successfully
  acquired issue, text-version and current duplicate-link records under the
  predefined ingestion and reconciliation rules. Record observed upstream
  changes, incomplete acquisition conditions, per-repository fingerprints, row
  counts and exclusions. No later refresh enters the frozen evaluation corpus.
- **Code:** the exact rehearsed commit named in the protocol freeze (section
  6). It contains the R6 dataset builder, scorer and decision tool, and they
  have passed the rehearsal on uv and ruff. A later commit that only adds
  documentation or a freeze record does not change which commit evaluates; the
  freeze names it. No code, setting or rule changes after the freeze except
  through the defect rule in section 8.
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
  version the field is empty.

  For each field, use the latest version whose validity at the query timestamp
  can be supported by the available history. When a known incomplete
  edit-history interval prevents determining which version was in force, treat
  that field as unavailable for the affected interval. Do not silently carry
  an older retained version across an interval known to contain missing
  intermediate edits. Do not substitute a later version. An unavailable field
  contributes empty text under the existing missing-text policy. Record the
  number of affected historical fields, candidate documents and evaluation
  queries. Distinguish recoverable initial content from complete intermediate
  history.

  How this rule is applied (fixed on uv and ruff, before any R6 data):

  - GitHub stores at most 100 edits of a text: the original and the 99 newest.
    A body with 100 stored versions is unavailable from just after the original
    until the second stored version.
  - A stored version marked as a gap is unavailable until the next version.
  - A title is unavailable between two renames whose old and new title do not
    fit together.
  - The newest stored body can differ from the current text although no edit is
    missing: GitHub does not record a ticked checkbox as an edit, and it
    rewrites issue references itself when an issue moves to another repository.
    The approved policy for this case follows below.
  - The original text at creation stays available, so queries do not change.
    Snapshot uses the current text and does not change.

  Policy for unrecorded changes, approved by the Advisor on 2026-12-25:

  When the newest stored historical body differs from the currently returned
  body, but no intermediate edit history is known to be missing, the newest
  stored historical version may remain in force if the entire difference is
  attributable exclusively to recognized checkbox-state changes, verifiable
  GitHub-generated issue-reference rewrites associated with issue transfers, or
  insignificant formatting differences arising from those transformations.

  Normalization is used only to classify the discrepancy.

  Historical Replay must continue to use the stored historical text itself. It
  must not substitute the current body, insert subsequently rewritten
  references, or introduce future content.

  Normalization must be deterministic, narrowly scoped and frozen before final
  repository access.

  Whitespace normalization must not conceal substantive changes to source-code
  indentation, code blocks, technical logs or other meaningful content.

  If any unexplained substantive difference remains, treat the affected body as
  unavailable after the last supported historical version until a valid version
  can again be established.

  This exception does not override the missing-history policy for known
  intermediate edit-history gaps.

  Count and report all applications of this exception by repository and
  discrepancy category.

  The exact test for this policy. All of these must hold, otherwise the
  difference is unexplained:

  1. GitHub's time of the last edit of the body equals the time of the newest
     stored version, or GitHub records no edit and only the original is stored.
  2. Both texts are cut at two kinds of places: a checkbox `[ ]` or `[x]` right
     after a list marker at the start of a line, and an issue or pull request
     reference, written `#N`, `owner/name#N` or
     `https://github.com/owner/name/issues/N` (or `/pull/N`). Everything between
     these places is identical byte for byte. **No white space is ignored.**
     The number, order and kind of the places are the same.
  3. Text in code blocks and inline code is not cut; it must be identical.
  4. A checkbox may differ only in its mark. A reference may differ in two ways:
     the new form is the full name of the same issue (`#7` in `own/repo` becomes
     `own/repo#7`), or it names another address because the issue moved. A short
     reference may not lose its repository, and an address stays an address; the
     anchor of a comment may be lost when the issue moved.
  5. A moved address counts only if GitHub confirms it: one read-only request
     for the old address, made during the single acquisition, must lead to the
     new one. After a network error the request is repeated before the dataset
     freeze; any other answer means unexplained.

  Categories in the report: checkbox; full name of the same issue; moved issue;
  their combinations; unexplained.

  Effect on the development data (Manager's calculation): six issues are at the
  limit (uv 2658, 22043; ruff 970, 4798, 10578, 18972). In Replay some ranks
  move, but no Hit@1, 3, 5 or 10 changes for BM25 60, dense 1 or hybrid 13, and
  MRR@10 changes by at most 0.0002. Hit@5 for Replay titles stays 176, 199 and
  210 of 439. The 210 belongs to the fixed hybrid 13; the cross-scored hybrid of
  the development report, 205 of 439, is a different number and stays as it is.
  In 37 issues (3 uv, 34 ruff) the newest version differs from the current text.
  All pass the test: 22 checkbox, 4 full name of the same issue, 5 moved issue,
  4 both kinds of reference, 2 checkbox with both kinds of reference. GitHub
  confirmed all 18 moved addresses. None is unexplained.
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

The primary and secondary contrasts use a prespecified fixed-sequence
interpretation for confirmatory superiority claims. Evaluate the primary
contrast first. A positive confirmatory superiority claim for the primary
contrast requires its prespecified two-sided 95% interval to lie entirely
above zero. Only if the primary superiority condition is met may the secondary
superiority contrast be interpreted confirmatorily under the same criterion.
Otherwise the secondary estimate and interval are still reported in full as
supporting evidence. No contrast is suppressed or substituted. This sequence
does not modify the separate product-default decision rule, which uses the
predefined unrounded point estimates.

If any final repository has no eligible primary queries, or if a required
primary estimate cannot be calculated, the four-line default decision is not
applied. Record the condition and stop for review before making a
release-default decision. Do not silently remove the repository, redefine the
population or substitute a different metric.

For secondary or informational panels containing no eligible observations,
report the panel as unavailable with its denominator and reason. Do not
represent an undefined result as zero.

All other results are **information only**, reported together regardless of
direction: hybrid, R0, Hit@1/3/5/10, MRR@10, direct Hit@5, Snapshot, both
modes and both query forms, every repository and pooled and average scope,
long errors if there are enough, sensitivity, query outcome wins/losses,
answer/query lengths and speed. GitHub search is not part of this run; a later
reference under `eval/protocol-github.md` never affects the decision.
Long-error patterns are the frozen R2a patterns; if fewer than **20** eligible long-error queries exist, report only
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
contrast, and that it does not prove equivalence. If line 2 applies, state plainly that dense stays the default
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

R6 uses two ordered freeze records.

The protocol freeze is created before accessing any final repository data. It
contains the approved protocol SHA-256, exact rehearsed code commit, frozen
model manifest identity, settings configuration identities, scoring
procedures, dataset construction rules, decision rule and the successful
development rehearsal record. Manager approval and the Advisor authorization
of 2026-12-25 apply to the protocol freeze.

Only a valid protocol freeze permits the single final acquisition.

The dataset freeze is created after acquisition and before any final ranking
is calculated. It contains the protocol-freeze identity, acquisition
timestamps, per-repository corpus fingerprints, immutable dataset identity,
eligible query and cluster counts, exclusion accounting, permitted text-free
references and all required consistency checks.

The dataset freeze must not modify the previously approved protocol, code,
settings, ground-truth rules, eligibility rules or decision rule.

Only a valid protocol freeze and a matching valid dataset freeze together
permit the single scoring pass.

The actual dataset fingerprints are intentionally absent from the earlier
protocol freeze because the data have not yet been acquired.

1. Rehearsal on uv and ruff, then the protocol freeze, signed by the Manager.
   No R6 repository is accessed before this.
2. The single acquisition of the three repositories: issues, text versions and
   current duplicate links. Verify row counts, fingerprints, link accounting
   and exclusions only. Do not read rankings or compute Hit or MRR. If a
   defect prevents a valid complete corpus, stop and fix before proceeding.
3. Build the dataset: repository, issue number, timestamps, cluster id and
   members, earlier members, direct target, eligible forms, hashes,
   fingerprints, corpus time and all exclusions. The committed evaluation
   dataset and result artifacts contain only permitted text-free identifiers,
   timestamps, eligibility information, hashes, counts and source references.
   Raw query text, issue titles, bodies and comments remain outside committed
   artifacts. The evaluator resolves source content from the verified frozen
   private corpus and validates its fingerprints before scoring. Then create
   the dataset freeze. **No score has been seen.**
4. In a fresh process run the one R6 evaluation pass with exactly these four
   systems and the two prespecified comparisons. Do not read any ranking
   outcome, interim comparison or per-query result until the pass is
   complete; no peeking, early stopping, retry or alternative run. Run the
   predeclared reporting panels from the same frozen outputs.
5. Report all results (including unfavourable, ties and exclusions), the
   decision required by §4, the reasons and both checked intervals. Stop. No
   R6 data are reused for tuning or setting choice.

## 7. Outputs

After an approved run (git-ignored): `runs/r6/results.json`,
`runs/r6/per-query.jsonl` and a report clear about unfavourable results.
Per-query rows contain repository/number, mode, query form, eligible forms,
first-correct rank, direct-target rank, top-10 issue numbers and config hash,
no text. Report all exclusions and the numbers-only dataset. The reports are
private; publication needs the Product Owner's approval.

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

A technical interruption before completion preserves all available artifacts
and execution logs. A restart or resume must retain the identical approved
protocol, code, settings and frozen dataset. No partial retrieval performance
results may be inspected or used for decisions.

A material implementation defect requires the documented defect procedure and
separate authorization for the permitted repeat.

An invalid or corrupted freeze that cannot be restored to its verified
identity ends the confirmatory run. Do not silently acquire replacement final
data after observing scoring outcomes.

## 9. Record

No playwright, vite or pydantic data, query or label was accessed to write
this protocol; the R0 pair counts and the planning power above are the only
planning numbers. Reviewed text: SHA-256
`6c066949c14d07f6b57126980ede8d88025a164a96e7ca7e1e8bc3beaa438040`. The
Advisor required seven amendments, which are included here: history gaps
(3.3), corpus time (1), order of the confirmatory claims (4), two freeze
records (1, 6), text-free files (6), undefined cases (4), defects and
interruptions (8). SHA-256 of the text with these amendments:
`cd2b5f3a6872bfa4d8c2664caad83c1a9b56ed09ba7b877bc10290469203230b`. The policy
for unrecorded changes in 3.3 was approved afterwards, on the same day, and is
the only addition since then. The final SHA-256 is written in the protocol
freeze.
