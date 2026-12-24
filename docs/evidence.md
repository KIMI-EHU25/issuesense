# Resolution evidence

IssueSense reports what GitHub shows about how an issue was resolved. It does
not decide that an issue is fixed. A closed issue is not a fixed issue, and a
merged pull request (PR) is not proof of a fix.

## Commands

```sh
uv run python -m issuesense.evidence fetch astral-sh/uv
uv run python -m issuesense.evidence show astral-sh/uv 12441
```

`fetch` uses the existing GitHub GraphQL client and its bounded retries. It
works only on issues already stored by ingestion. `--limit`, `--batch-size`,
`--retry-incomplete` and `--refresh` are available for development and
recovery. Output contains numbers only: status counts, API points, retries,
duration and error-type counts. It never prints issue text or an author.

The default work list is: issues without an evidence state, issues whose last
evidence fetch failed, and issues whose `updated_at` is newer than the
`issue_updated_at` recorded with the evidence. A complete second run therefore
selects nothing and writes nothing. Each issue is committed in its own
transaction, so an interrupted or rate-limited run continues from the next
unfinished issue. A network or rate-limit stop is reported as `interrupted`
and the command exits non-zero; completed batches remain stored.

## What is fetched

For a batch of stored issue node IDs, one GraphQL query asks for:

* `closedByPullRequestsReferences` with `includeClosedPrs: true` and a second
  variant with `excludeUserLinked: true`; links have source
  `closing_reference` and relation `closing`. The second variant is used to
  compute `manually_linked`; it is not assumed to be a subset without being
  checked.
* `CLOSED_EVENT` and `REOPENED_EVENT` timeline items. A PR closer becomes a
  `closed_event` link; a commit closer is looked up through
  `associatedPullRequests` and becomes a `closed_event_commit` link. The last
  closing and reopening times are stored on the state row.
* `CROSS_REFERENCED_EVENT` items whose source is a PR; these are `mentioned`
  links with source `cross_reference`.
* All comments, including author association, author kind (user, bot,
  deleted) and an in-memory issue-author comparison. Author logins and IDs are
  never requested, stored or logged. Comment bodies go only to the database.
* PR node ID, real repository, number, title, state, timestamps and URL. Every
  nested connection follows its cursor. Closing PRs also store up to 100
  changed files; `files_complete` says whether 100 was all of them. A PR of
  another repository that only mentions the issue stays stored, but it is not
  shown as an item and gives no `related_merged_pr` label. Closing PRs of
  other repositories remain visible.

Comment text that names a PR is looked up by repository number for team
comments. A merged referenced PR becomes a `comment_text` link (relation
`mentioned`); the rules still decide whether the comment is a fix reference.

Numbers come from initial small pages in a batch. Batch prefetch collects
closing-PR file pages and comment PR lookups into shared requests; remaining
page cursors are followed per issue. A connection that cannot be completed
makes the issue `incomplete`, with an error type. A complete fetch removes
stale comments, links and changed files for that issue. A failed fetch stores
`failed` plus the error type and does not stop other issues.

## Rules

`src/issuesense/evidence/rules.py` contains `RULES_VERSION` and deterministic
text rules. There is no model or LLM. Before matching, quoted lines, fenced
code blocks and HTML comments are removed. Bot and minimized comments are
ignored. "Team" means GitHub's listed `OWNER`, `MEMBER` or `COLLABORATOR`
association at fetch time; it is not a claim about current authority.

Comment kinds, in priority order:

* `fix_reference`: a team comment names a specific stored, merged PR with
  fix/resolve/address wording. "Should be resolved by #123" counts and the
  excerpt keeps that wording.
* `declined`: the issue is closed as not planned and a team comment gives a
  reason.
* `workaround`: the comment offers a workaround. Questions and denials do not
  count; other users' affirmative workarounds do, with their role shown.
* `explanation`: a team comment explains why the behaviour happens or is
  intended.
* `unclassified`: if nothing matches, at most two of the latest team comments
  are shown as plain source links without a label. A later team comment that
  contradicts a fix is also shown this way.

Labels are computed separately from states, links and comment kinds. A closed
issue with a merged closing PR is `closed_by_merged_pr` only when it was not
reopened after that merge and no later team comment says the problem remains.
Reopened-after-fix or a later contradiction removes `closed_by_merged_pr` and
`fix_reported_by_team`; the contradicting source stays visible next to the
fix. `related_merged_pr` covers a merged closing PR on an open/reopened issue
or a merged PR of the same repository that only mentions the issue. A closed
issue without a merged closing PR, a team fix report, a duplicate or a
reasoned decline is
`closed_without_verified_fix`. An open issue with no other evidence is
`open_without_evidence`. `not_checked` is the only label for `not_fetched` or
`failed`.

## Provider

`StoredEvidenceProvider.get_many` reads only the database. It returns one
`IssueEvidence` per requested node ID even when the issue has no state row.
It issues a fixed number of SQL queries independent of the number of issues.
It returns at most eight evidence items, best first, with `items_total` and
`truncated`; excerpts are at most 400 characters, start with the matched
sentence and continue with the text after it. A numbered list marker such as
`1.` does not end the sentence. A removed fenced code block is represented by
`[code block]`. Control and invisible characters are removed. Every source URL
starts with `https://github.com/`. No score or confidence number is exposed.
