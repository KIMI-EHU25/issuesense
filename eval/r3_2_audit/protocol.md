# R3.2 confirmation audit protocol (frozen before judging)

Date: 2026-12-25. Rules: `RULES_VERSION = 1.2`; all four comment kinds are
switched off, so the labels audited here come from GitHub's own records
(closed-by event, merged PR link, duplicate link/state, reopening state).
The product's comment items are neutral and never expose a kind label.

## Populations and draw

Claims are one issue-label pair from the current `StoredEvidenceProvider`
output for the repository. The populations are all current question claims in
uv; issues in any earlier audit, the development set or M1, development
duplicate clusters, the previously prepared after-switch selection, and
discarded 1.2 candidate selections are excluded. The exclusion list is
`excluded_issues.json` (1157 issues). Selection is an independent
`random.Random(seed).sample` per group.

* uv: 120 claims, seed **20261227**: 50 `closed_by_merged_pr`, 40
  `related_merged_pr`, 15 `duplicate`, 15 `reopened`. The frozen selection is
  `selection_uv.jsonl`.
* ruff: 100 claims, seed **20261228**: 60, 25, 10, 5 in the same order. Only
  after E2 has complete evidence for at least 95% of ruff issues; the
  provider will be called with `audited_repositories=("astral-sh/uv",
  "astral-sh/ruff")` only inside the audit script. Its selection is
  `selection_ruff.jsonl` and is committed before any ruff verdict is made.

`source_url` is the main item to inspect; `source_urls` lists the other
merged-PR links for `related_merged_pr`. For `duplicate`, read the current
duplicate link/state reason and target title. For `reopened`, read the issue
state/times. For `closed_by_merged_pr` read the issue title/text and the PR,
and check that the last closing event names that PR or its commit.

## Verdict rule (chosen before the first claim)

Judge by source, not by a rule's mechanics. Ask: does the source say what the
label says, and would a developer who reads the label be misled?

* **correct**: the source supports the label as a statement and would not
  mislead a developer.
* **wrong**: the source contradicts or does not support the label, in a way
  that would mislead a developer.
* **unclear**: the stored source is insufficient or genuinely ambiguous.

For `closed_by_merged_pr` the label is the GitHub closing relationship, not a
claim that the change truly fixes the problem. `related_merged_pr` claims a
relationship, not a fix. `duplicate` claims the duplicate link/state, not that
the target is resolved. `reopened` claims the reopening state, not that the
issue remains unresolved.

Every claim gets one original sentence describing what the issue asks and
what the PR or link does; standard sentences are not used. `correct`,
`wrong`, and `unclear` are written only into `claims_final_uv.jsonl` and
`claims_final_ruff.jsonl`, with a reason and that sentence. No verdict is
written in this protocol, a selection file, or the report before the Manager
asks.

## Reporting

Report per category: judged, correct, wrong, unclear; precision excluding
unclear and with unclear counted wrong; 95% Wilson intervals; and the two
totals: equal-size sample and weighted by the live uv claim population
(closed_by_merged_pr 2691, related_merged_pr 1588, duplicate 283, reopened
207; denominator 4769 at this freeze). A label below 95% is reported, not
silently assumed safe. Decisions after this audit: no rule changes; ruff
evidence is switched on only by the Manager.
