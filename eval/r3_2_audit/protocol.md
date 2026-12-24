# R3.2 confirmation audit protocol — final freeze

Date: 2026-12-25. Rules `RULES_VERSION == 1.2`. All four comment kinds are
switched off, so audited labels come from GitHub's own records. Evidence code
E1/E3 and the final update-command code are committed with this freeze.

## What each label means

* `closed_by_merged_pr`: the issue is closed and the last closing event names
  a merged PR or its commit. It is a closing relationship, not proof the PR
  fixes the reported problem.
* `related_merged_pr`: a merged closing PR that does not qualify above, or a
  same-repository merged PR linked by a mention. It means a relationship, not
  a fix or a cause.
* `duplicate`: GitHub has a current duplicate link or its state reason is
  DUPLICATE. It does not say the target is resolved.
* `reopened`: a reopening event is stored or GitHub's state reason is
  REOPENED. It does not say the issue is still open or unfixed.

## Sources counted

`source_url` is the primary source; `source_urls` lists the other linked
merged PRs when provider output has them. For `closed_by_merged_pr` read the
issue title/text and the PR title/text, and check the last closing event
names that PR or its commit. For `related_merged_pr` read the issue and every
relevant merged PR source in `source_urls`. For `duplicate` read the current
link target and its issue text. For `reopened` read the issue's GitHub
state/reopening record. Comment text is not a label source in this round.
The claim does not have to prove a fix.

## Selection

The claim universe is the current `StoredEvidenceProvider` output (all uv
issues; for ruff only this audit script passes ruff in `audited_repositories`,
the product default stays uv-only). Excluded are every issue in the union in
`excluded_issues.json` (1464 uv numbers): all earlier audits and dev/M1
selections, Manager samples, all 83 declined claims, the 46 + 18 closing
cases, 11406 and 14860, discarded candidate selections, the void uv selection
below, and all earlier claim/verdict issue sets. The uv eligible pools are
2115 closed, 1127 related, 221 duplicate and 138 reopened.
The old uv selection (commit 9621f6d, 50/40/15/15, seed 20261227) and old
ruff selection (commit cb697bd, 60/25/10/5, seed 20261228) are void and excluded.
The old uv selection had 119 distinct issues; the old ruff one had 100;
those are in the union / `excluded_ruff_void_selection.json`.

* uv: 120 claims, seed **20261229**, exactly 30 of each kind.
* ruff: 100 claims, seed **20261230**, exactly 25 of each kind. Only the
  100 issues of the void ruff selection are excluded; no ruff issue was in
  an earlier audit. E2 was already at least 95% complete before this draw
  (8539 complete, 1 incomplete at freeze).

For each group, the eligible claims are sorted deterministically before the
seeded shuffle, then chosen without reuse of an issue across groups. Where not
enough unused distinct issues exist, all are taken and the shortfall is
stated. The frozen selections are `selection_uv.jsonl` and
`selection_ruff.jsonl`; they contain no verdicts. No redraw is allowed.

## Rubric (fixed before the final claims are judged)

Ask: does the source say what the label says, and would a developer who
reads the label be misled?

* **correct** — the source supports the label and would not mislead.
* **wrong** — the source contradicts or does not support it in a way that
  would mislead a developer.
* **unclear** — the stored source is insufficient or genuinely ambiguous.

A claim with verdict unclear does **not** count as confirmed correct for the
release gate. A kind with no checkable case gets no approval. Each claim gets
its own sentence naming the issue's request and the PR/link's action; no
fixed reasons. Gate: `closed_by_merged_pr` must be all correct (30/30 uv,
25/25 ruff); every other kind may have at most one not-correct (29/30 uv,
24/25 ruff), and at least 95% of all sampled claims must be confirmed correct.
A failing kind is switched off by the Manager.

## Sealed output and reporting

Per-claim verdicts are only in `claims_final_uv.jsonl` and
`claims_final_ruff.jsonl`, beside the selections. Do not use the void
`discarded_r3_2_*` claims. The report says only "verdicts sealed"; numbers
are withheld until the Manager asks. No rule changes after this freeze; ruff
evidence is switched on only by the Manager. Every earlier selection and
verdict is kept, including the two void ones; see
`.private/research/r3_audit/AUDIT_HISTORY.md`.
