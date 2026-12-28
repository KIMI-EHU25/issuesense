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
`--retry-incomplete`, `--refresh` and `--no-refresh-open-prs` are available
for development and recovery. Output contains numbers only: status counts,
API points, retries, duration and error-type counts. It never prints issue
text or an author.

The default work list is: issues without an evidence state, issues whose last
evidence fetch failed, and issues whose `updated_at` is newer than the
`issue_updated_at` recorded with the evidence. It also adds at most 100
completed issues whose linked pull request was still stored `OPEN` and was
last seen more than 24 hours ago, oldest first; this catches a linked PR that
was merged after the issue's own `updated_at` stopped changing. Rechecking
refreshes `last_seen_at`, so an immediate second run selects nothing; the
bound is `OPEN_PR_REFRESH_LIMIT` and the age is `OPEN_PR_REFRESH_AFTER` in
`evidence/fetch.py` (`--no-refresh-open-prs` disables this extra work).
Otherwise a complete second run selects nothing and writes nothing. Each
issue is committed in its own transaction, so an interrupted or
rate-limited run continues from the next unfinished issue. A network or
rate-limit stop is reported as `interrupted` and the command exits non-zero;
completed batches remain stored.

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
* All comments, including author association and author kind (user, bot,
  deleted). The query also asks for the account IDs of the issue author and the
  comment authors. They are compared in memory, and only the answer to "did the
  commenter open the issue" is stored; the IDs are not stored or logged. This
  fetch does not ask for logins; the issue import does, see
  [Privacy](../README.md#privacy). Comment bodies go only to the database.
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
code blocks' contents and HTML comments are removed; a removed code block is
shown as `[code block]` in an excerpt. Bot and minimized comments are
ignored. "Team" means GitHub's listed `OWNER`, `MEMBER` or `COLLABORATOR`
association at fetch time; it is not a claim about current authority.

Comment kinds, in priority order:

* `fix_reference`: a team comment names a specific stored, merged PR with
  fix/resolve/address wording. "Should be resolved by #123" counts and the
  excerpt keeps that wording; naming an earlier fix while saying the problem
  may still exist does not count.
* `declined`: the issue is closed as not planned and a team member speaking
  for the decision gives the reason near the closing (within 30 days). An
  opinion in a discussion is not enough.
* `workaround`: the comment offers a workaround and contains something a
  reader can do: a command, a code block, a setting, an option, a version to
  pin or a link to exact steps. Questions, denials, agreement with an
  existing workaround, reports that someone suggested one, internal-code
  descriptions and feature proposals do not count; other users can offer
  workarounds and their role is shown.
* `explanation`: a team comment gives the reason for the present behaviour or
  says it is intended. Plans, implementation advice, "we do not support X
  yet" without a reason, and guesses such as "I do not know if" do not count.
* `unclassified`: comments are no longer labelled in the Beta. At most three
  comments per issue are shown as plain source links: the latest eligible
  comments, newest first, with ties broken by `created_at` and then node ID.
  Eligible means a stored public comment that is not by a bot, not minimized,
  and not empty after quoted lines and HTML comments are removed. The
  author's role does not matter, and there is no length or greeting filter.
  The excerpt starts at the beginning of the cleaned comment. The order is
  not a label. If fewer comments than `comments_total` are stored, the
  evidence availability is `incomplete` rather than `complete`, so the page
  can say the newest comment might not be the latest.

`DISABLED_COMMENT_KINDS` in `rules.py` is the one Beta switch: a comment kind
whose audited precision is below 90% (unclear cases excluded) is listed
there, and its comments become unclassified source links with no label. The
current Beta value is all four kinds: `fix_reference`, `workaround`,
`explanation` and `declined`. `fix_reference` is off because one audited
comment would have made a wrong "fixed" statement; the other three are below
the 90% gate. For `declined` every one of the 83 uv comments was checked:
43 correct, 32 wrong (mostly "closing due to lack of follow-up"), 8 unclear.
The disabled comments remain visible as unclassified source links, so in the
Beta a resolution label only comes from GitHub's own records.
Every comment is returned as `unclassified`; their position gives no kind
label. A later contradicting team comment still withholds
`closed_by_merged_pr`; that is a label caution, not a reason to choose which
comments appear. The stored comment rules and all four switched-off kinds
remain in `rules.py` for later research, but the displayed comment list is
the same no matter what the classifier returns.

## Labels: what each one says and does not say

* `closed_by_merged_pr`: the issue is closed, a closing PR is merged, the last
  closing event names that PR or its commit, and it was not reopened or
  contradicted after the merge. It does not mean the PR actually fixes the
  reported problem or proves the cause.
* `related_merged_pr`: a merged closing PR that does not meet the
  `closed_by_merged_pr` test, or a same-repository merged PR that only
  mentions the issue. It does not mean the PR caused the close or fixed it.
* `fix_reported_by_team`: a listed team comment points to a stored merged PR
  as the fix or as addressing the issue. It does not independently verify
  that the PR fixes the issue.
* `documented_workaround`: a comment offers a usable workaround. It does not
  mean the team recommends it or that it is safe for every setup.
* `documented_explanation`: a team comment gives the reason for the behaviour
  or states the design intent. It does not mean the behaviour is desirable
  or that the explanation is complete.
* `declined`: the issue is closed as not planned and a team member gives a
  reason near the closing. It does not mean nobody would accept a future
  proposal or that the reason was recorded by GitHub as the official one.
* `duplicate`: there is a current duplicate link or GitHub's state reason is
  DUPLICATE. It does not mean the duplicate target is resolved or that the
  link is still accurate.
* `reopened`: a reopening is stored or GitHub's state reason is REOPENED. It
  does not say whether the issue was later closed again or fixed.
* `closed_without_verified_fix`: the issue is closed, not a duplicate or
  reasoned decline, and there is neither a qualifying merged closing PR nor a
  team fix report. It does not mean the issue is unfixable or still broken.
* `open_without_evidence`: the issue is open and no resolution evidence label
  was found. It does not mean no workaround or discussion exists outside the
  stored sources.
* `not_checked`: the evidence fetch is missing or failed; no other label is
  given. It is a data-state label and says nothing about the issue itself.

Labels are computed separately from states, links and comment kinds, so
several can appear together. Reopened-after-fix or a later contradiction
removes `closed_by_merged_pr` and `fix_reported_by_team`; the contradicting
source stays visible next to the fix.

## Provider

`StoredEvidenceProvider.get_many` reads only the database. It returns one
`IssueEvidence` per requested node ID even when the issue has no state row.
It accepts `audited_repositories` (default `astral-sh/uv` and
`astral-sh/ruff`); issues in every other repository are returned as
`not_fetched` with `not_checked` even when evidence rows exist, while they
remain searchable. A repository is added only after an audit of its own.
It issues a fixed number of SQL queries independent of the number of issues.
It returns at most eight evidence items, best first, with `items_total` and
`truncated`. `items_total` includes every eligible comment even when only the
latest three comment items are returned; `truncated` is true whenever an item
or eligible comment is omitted. Excerpts are at most 400 characters and start
at the beginning of the cleaned comment. A removed fenced code block is represented by
`[code block]`. Control and invisible characters are removed. Every source URL
starts with `https://github.com/`. No score or confidence number is exposed.

## Audit status

Date: 2026-12-25, rules version 1.2. The sample used issues that were not in
any earlier evidence audit, and the code, the questions and the limits were
fixed before the first claim was judged. Two AI agents judged every claim separately
against GitHub, without seeing each other's answers. The
table counts a claim as correct only if both agents did.

| Label | uv | 95% interval | ruff | 95% interval |
|---|---|---|---|---|
| `closed_by_merged_pr` | 30 of 30 | 0.89 to 1.00 | 25 of 25 | 0.87 to 1.00 |
| `related_merged_pr` | 30 of 30 | 0.89 to 1.00 | 24 of 25 | 0.80 to 0.99 |
| `duplicate` | 30 of 30 | 0.89 to 1.00 | 25 of 25 | 0.87 to 1.00 |
| `reopened` | 30 of 30 | 0.89 to 1.00 | 25 of 25 | 0.87 to 1.00 |

Afterwards one person, the project owner, checked ten of the 220 claims against
GitHub without seeing the answers of the AI agents. The ten were drawn at random
within the four labels. All ten were judged correct (95% interval 0.72 to 1.00).
This is a small spot check, not an independent annotation of the sample.

In the sample 219 of 220 claims are correct. Separately, the two judges gave the
same answer for 219 of 220 claims. The two numbers are equal by chance and mean
different things: both judges found the one claim that is not correct (ruff
3893, related PR 10158), but one called it wrong and the other unclear.

That claim rests only on a comment of a project member that names a PR in
passing. This is the weakest source of `related_merged_pr`: 484 of 1,588 labels
in uv and 236 of 1,450 in ruff have no other one. One AI agent read 60 more of
them, chosen at random, 30 per repository: in 55 the PR deals with the subject of
the issue, in 5 it is mentioned in passing (95% interval of the share 0.82 to
0.96). The label stays, because it only says that the PR is related, and the
page links the source. The samples are small: they do not prove that 95% of all labels are
correct. "Correct" means that the label says what GitHub records. It does not
mean that a problem was solved.
