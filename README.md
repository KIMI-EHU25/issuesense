# IssueSense

IssueSense is a local developer tool for finding related historical GitHub
issues and inspecting the evidence surrounding their history. The current
implementation covers issue ingestion, reconstructable title/body history,
duplicate-link evidence, and content-level spot verification. Search,
embeddings, comments and resolution discovery are not part of this scope.

## Requirements and isolation

- Python 3.12 and [uv](https://docs.astral.sh/uv/).
- A Docker daemon. This environment uses a dedicated Colima VM named
  `issuesense`, with context `colima-issuesense`. Other Docker installations
  work too: omit `DOCKER_CONTEXT` and use the usual Docker context. This
  project uses port `127.0.0.1:55432` only and a named volume
  `issuesense_pgdata`.
- `gh` authentication or `GITHUB_TOKEN`. The token is read into memory only;
  it is never logged, written or included in reports.
- The Docker image is pinned to
  `pgvector/pgvector:1.0.0-pg18-bookworm@sha256:a4ef0e037c156e06c65a59e5633ef42cb70bf7c4008a48b2d36ebad76aa34784`.
  It contains PostgreSQL 18.7 and pgvector 1.0.0.

For the dedicated Colima VM, create and start only the IssueSense profile.
Do not switch the global Docker context or change the default profile:

```bash
colima start issuesense --cpus 2 --memory 4 --disk 30 --activate=false
```

When using that VM, set `DOCKER_CONTEXT=colima-issuesense` for Docker commands.
If you use another Docker installation, omit that variable. The commands below
show the dedicated context where needed.

## Local setup

```bash
cp .env.example .env
# Edit .env and choose a local-only database password. Never commit .env.
# If the existing named volume already exists, reuse its password.

export DOCKER_CONTEXT=colima-issuesense   # omit for other Docker installations
docker compose up -d --wait
uv sync --frozen
uv run alembic upgrade head

# Restore the separate evaluation database from the frozen snapshot.
shasum -a 256 -c data/snapshots/dev-v1.dump.sha256
DOCKER_CONTEXT=colima-issuesense docker compose exec -T postgres \
  dropdb --if-exists --force -U issuesense issuesense_eval
DOCKER_CONTEXT=colima-issuesense docker compose exec -T postgres \
  createdb -U issuesense issuesense_eval
DOCKER_CONTEXT=colima-issuesense docker compose exec -T postgres \
  pg_restore -U issuesense -d issuesense_eval --no-owner \
  < data/snapshots/dev-v1.dump
```

With a Docker VM (including Colima), place the repository clone in a folder
the VM can see, such as your home folder. An unsupported location produces an
empty init-script mount and `issuesense_test` is not created.

Compose creates both `issuesense` and `issuesense_test`. The image's `PGDATA`
is `/var/lib/postgresql/18/docker`, so the named volume is mounted at
`/var/lib/postgresql` (not `/var/lib/postgresql/data`). Verify the running
stack with:

```bash
DOCKER_CONTEXT=colima-issuesense docker compose ps
uv run alembic current
```

If Docker Hub is unavailable, the same digest can be fetched from the public
Google registry mirror and tagged locally with the canonical name:

```bash
DOCKER_CONTEXT=colima-issuesense docker pull \
  mirror.gcr.io/pgvector/pgvector@sha256:a4ef0e037c156e06c65a59e5633ef42cb70bf7c4008a48b2d36ebad76aa34784
DOCKER_CONTEXT=colima-issuesense docker tag \
  mirror.gcr.io/pgvector/pgvector@sha256:a4ef0e037c156e06c65a59e5633ef42cb70bf7c4008a48b2d36ebad76aa34784 \
  pgvector/pgvector:1.0.0-pg18-bookworm
```

## Commands

```bash
uv run issuesense ingest astral-sh/uv --full   # initial full scan
uv run issuesense ingest astral-sh/uv          # incremental scan
uv run issuesense verify astral-sh/uv          # live content-level spot check
uv run issuesense evaluate                     # frozen 72-setting R2a1 (B2) benchmark
uv run issuesense index astral-sh/uv           # build the local bm25s index
uv run issuesense search astral-sh/uv < query.txt
uv run issuesense status                       # local counts and latest run
```

Only repositories listed in `ISSUESENSE_ALLOWED_REPOSITORIES` are accepted.
The default is `astral-sh/uv`; `ingest` takes an `owner/name` slug, never a
URL. An unfinished `running` sync is resumed by the next `ingest` call, even
if the command line requested a different mode. `--full` starts from the
beginning only when no unfinished run exists. Without `--full`, a repository
needs a successful baseline; otherwise the command tells you to run `--full`.

`status` does not need a GitHub token. `ingest` and `verify` use `GITHUB_TOKEN`
when set, otherwise they call `gh auth token` internally.

The ingest summary prints `failed_issues=...`, and `status` prints
`latest_run_errors=...`, listing the latest run's failed issue numbers and
error types as `issue_number:error_type` entries (`global` when a run-level
error has no issue number). Only numbers and error types are shown; no issue
text is printed.

## Evaluation and local BM25 search

`issuesense evaluate` runs the corrected frozen protocol in
`eval/protocol-r2a1.md` (tokenizers A and B2, 72 settings) against
`eval/datasets/dev-v1.json`. The old r2a protocol and results remain frozen;
both results are reported. Evaluation reads the separate
`issuesense_eval` database named by `ISSUESENSE_EVAL_DB_NAME` (or an explicit
`ISSUESENSE_EVAL_DATABASE_URL`), never the product database. Restore it from
the verified `data/snapshots/dev-v1.dump` with the commands in Local setup.
It refuses to run if the database fingerprint no longer matches the dataset.
Results are written to the git-ignored `runs/r2a1/` directory: `results.json`
for setting selection, aggregates, comparisons and bootstrap intervals, and
`per-query.jsonl` for ranks and top-10 numbers. Neither contains issue text.
The chosen final setting is recorded in `eval/final-setting-r2a1.json`.

`issuesense index <repo>` builds a bm25s current-text index in the git-ignored
`indexes/r2a/` directory with a manifest holding the tokenizer version,
setting, config hash and content fingerprint. The content fingerprint hashes
sorted issue-number/content-digest pairs and does not include scan metadata
such as `last_seen_at`, so a no-change rescan keeps the index valid while a
content change through ingest invalidates it. `issuesense search <repo>`
refuses an index whose manifest does not match the current data and final
setting. Its output is tab-separated rank, issue number, title, state and
link. Titles replace tabs and line breaks by spaces and remove ANSI/OSC
control codes, other control characters and invisible/bidi characters,
while keeping the visible text of OSC 8 terminal links. `--limit` accepts
only 1 through 100. Prefer standard input for private query text because a
query supplied as a command-line argument remains in shell history:

```bash
uv run issuesense search astral-sh/uv < query.txt
# or, for non-private text:
uv run issuesense search astral-sh/uv "query words"
```

## Persistence model

The five application tables are the complete scope. Alembic also creates its
standard `alembic_version` bookkeeping table, which is not an application
table.

`repository`: `id`, `node_id`, `owner`, `name`, `last_successful_watermark`,
`created_at`, `updated_at`.

`sync_run`: `id`, `repository_id`, `mode`, `started_at`, `finished_at`,
`status`, `cursor`, `paging_complete`, `since_at`, `upstream_total_start`,
`upstream_total_end`, `inserted_count`, `updated_count`, `unchanged_count`,
`retry_count`, `api_points_used`, `error_list`.

`issue`: `id`, `repository_id`, `node_id`, `number`, `title`, `body`, `state`,
`state_reason`, `labels`, `created_at`, `updated_at`, `closed_at`,
`last_edited_at`, `url`, `title_recovery`, `body_recovery`, `content_digest`,
`upstream_status`, `details_complete`, `last_seen_at`.

`issue_text_version`: `id`, `issue_id`, `field`, `valid_from`, `text`, `source`,
`upstream_event_id`, `is_gap`, `version_key`, `sequence`.

`duplicate_link`: `id`, `duplicate_issue_id`, `record_key`,
`canonical_node_id`, `canonical_number`, `canonical_repository`,
`canonical_created_at`, `target_kind`, `target_typename`, `source`,
`evidence_event_id`, `marked_at`, `removed_at`, `removed_event_id`,
`is_current`, `marker_role`.

No username, author, email, avatar, profile URL or other structured identity
column is stored. `marker_role` contains only `issue_author`, `other_user`,
`bot` or `unknown`, derived by comparing logins in memory. Issue text is
untrusted data: it is stored as text but never executed, logged or put in
reports.

### Transaction and checkpoint rules

Each successful page is written in one database transaction together with its
`sync_run.cursor`, counters, totals and usage. A page error never commits.
The repository watermark is updated only after the complete run succeeds, and
is set to the run's `started_at`, never its completion time. Incremental runs
start at `watermark - ISSUESENSE_INCREMENTAL_OVERLAP_SECONDS` (default 300
seconds), so records sharing one `updatedAt` across a page boundary are
re-fetched. Upserts make that overlap harmless.

An invalid top-level cursor marks the run `failed` and starts a new full run
from the beginning (or a new incremental run from the last successful
watermark). Page fetch failures shrink the page size down to one issue after
repeated GraphQL errors or exhausted retries. At size one, a lightweight
identifier query finds the issue and the page is requested once more. If a
GraphQL error still persists, the issue is recorded as
`{"issue_number": ..., "error_type": ...}` and skipped; the run finishes as
`completed_with_errors` without moving the watermark. If that retried page
again exhausts its retry budget, the identifier query is made once more: a
successful reply proves GitHub is reachable, so the issue is recorded with
`error_type: "retry_exhausted"` and skipped; another retry exhaustion leaves
the run `running` for a later rerun. Nested invalid cursors restart that one
connection once from its first page; a second failure marks that issue's
record incomplete.

The default issue page size is 100 (the GraphQL connection maximum).

HTTP 5xx, connection resets, timeouts and rate limits are retried up to six
attempts with exponential jitter bounded by 60 seconds. `Retry-After` takes
priority over hourly reset; the hourly reset is used only when the reported
remaining quota is zero. A secondary-rate-limit response without
`Retry-After` waits at least 60 seconds. Authentication, permission and
unknown-repository failures stop immediately. If retries run out because of
network, 5xx or rate-limit errors (including overview or identifier queries),
the command exits non-zero but leaves the sync `running` at its committed
cursor; run the same ingest command again to resume. The sole issue-level
exception is the second successful identifier check described above: it
records that issue as `retry_exhausted` and continues, finishing
`completed_with_errors` without moving the watermark.

## Text history and recovery

`issue_text_version` stores a time-ordered sequence for each field. `sequence`
breaks equal-timestamp ties and `text_valid_at` selects the highest
`(valid_from, sequence)`. For `userContentEdits` (returned newest first), the
original API order is retained for ties; it is not replaced by node-ID order.

- Body versions come from `userContentEdits`, sorted by `editedAt`; each diff
  is treated as the full body valid at that time. `diff = null` and any edit
  with `deletedAt` become a gap (`text = null`, `is_gap = true`) — deleted text
  is not reconstructed. A null issue body is represented by an empty-string
  current version so that `null` remains reserved for gaps.
- Title versions come from `RenamedTitleEvent`: the first `previousTitle` is
  valid from issue creation; each `currentTitle` is valid from the event time.
- `UNCHANGED`: no edit/rename and no missing-history signal; one current
  version at creation time.
- `RECOVERED`: creation-time text was found, all pages and counts match, there
  are no gaps, and the final version equals the current text.
- `INCOMPLETE`: creation-time text was found, but a page/count is missing, a
  gap exists, a rename chain is broken, the last version differs from current
  text, or the edit `totalCount` is 100 or more (GitHub caps retained edits).
- `UNAVAILABLE`: creation-time text was not found, including a body whose
  `lastEditedAt` is set but has no edit entries.

Nested labels, edits and timeline connections are fetched to the end and
their `totalCount` is compared with the number fetched. A mismatch marks the
corresponding completeness flag (and `details_complete`) false and adds a
count-mismatch error.

When GitHub's capped edit window slides (a new edit pushes an old returned
edit out), reconciliation removes the version that is no longer in the
returned window. The recovery flag remains `incomplete` because a
100-entry window still cannot prove that all earlier history exists.

`content_digest` is SHA-256 of UTF-8 canonical JSON with sorted keys and no
insignificant whitespace, over exactly: `number`, `title`, `body` (CRLF→LF),
`state`, `state_reason`, sorted `labels`, `created_at`, `closed_at`
(UTC timestamps formatted as `YYYY-MM-DDTHH:MM:SSZ`). `updatedAt` is excluded
because comments change it.

## Duplicate-link evidence

`Issue.duplicateOf` is the source of current truth. At most one
`duplicate_link` row per issue has `is_current = true`; a partial unique index
also enforces this. That row is source `issue_duplicate_of` and takes
`marked_at` and `marker_role` from the latest matching
`MarkedAsDuplicateEvent` or `ClosedEvent` for the same target. All timeline
rows are history with `is_current = false`.

Events add earlier targets, `marked_at`, and matching `removed_at` /
`removed_event_id` for unmarked events. Removed, cross-repository and
newer-target links are retained. Targets that are missing or are not issues
are stored (`target_kind`) and counted rather than dropped. Evidence is never
labelled "maintainer-confirmed"; `marker_role` is only a classification.

After a complete, error-free full run, stored issues not observed in that run
are looked up by node ID. `upstream_status` becomes `present`, `transferred`
(now in another repository) or `not_accessible`. Missing/inaccessible is never
called "deleted". The lookup state is not changed for incremental runs or
runs with errors.

## Verification

`issuesense verify owner/name` re-fetches 20 randomly sampled stored issues
using `random.Random(7)` plus up to two lowest-numbered stored examples from
each targeted category: edited, renamed, unmarked duplicate, newer target and
incomplete history. If a category has no real example it says so. It compares
issue fields and digest, every text version (including gaps, sequence and
provenance), every duplicate evidence row, recovery flags and completeness.
Only issue numbers and mismatch area names are printed; no issue text is
printed. A non-zero exit code means at least one mismatch and must be
investigated.

## Tests and CI

With the Compose database healthy:

```bash
export DOCKER_CONTEXT=colima-issuesense
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run alembic upgrade head
uv run pytest -q
```

Tests use the real `issuesense_test` PostgreSQL database and hand-written
fixtures only; they make no network calls. A guard rejects any test database
URL whose database name is not exactly `issuesense_test`. The regular test
schema is reset from scratch and migrated at session start. Do not point
`ISSUESENSE_TEST_DATABASE_URL` at the development database.

`.github/workflows/ci.yml` runs lint, format check, type checking, migrations
and tests against a PostgreSQL/pgvector service. It has been reviewed locally
but cannot run until the repository has a remote and the workflow is pushed.

## Verified local snapshot (2026-12-23 UTC)

- Full ingest `run=3`: `completed`, 9,556 issues, upstream `9,556 → 9,556`,
  1,041 seconds, 7 retries, 292 API points, 0 errors.
- Immediate incremental `run=4`: `completed`, 0 fetched/changed, upstream
  `0 → 0`, 4 seconds, 0 retries, 5 API points.
- Stored rows: `issue=9556`, `issue_text_version=26283`,
  `duplicate_link=770`.
- Recovery counts — title: unchanged 8,516 / recovered 1,040 / incomplete 0 /
  unavailable 0. Body: unchanged 6,677 / recovered 2,783 / incomplete 14 /
  unavailable 82.
- Duplicate selection rule: closed-as-duplicate issue, current
  `issue_duplicate_of` link, same repository, target `created_at` earlier
  than the duplicate's. Result: 206 issues (the timeline-evidence variant
  gives 196). There are 231 current links in total; 61 links have missing
  targets.
- `verify`: 20 random (seed 7) + 10 targeted, 30 unique, 0 mismatches.
- Full upstream node-ID reconciliation: 9,556 upstream IDs == 9,556 stored
  IDs, 0 missing, 0 extra, 0 non-Issue typenames.
- Clean-clone run: lint, format, mypy, migration, and 94 tests passed; the
  development database semantic hashes were unchanged.

## Known limitations in this scope

- No comments, pull requests, changed files, resolution evidence, search,
  embeddings, evaluation, API, frontend or LLM features.
- Body `incomplete` is not solely a 100-edit-cap result. It can come from the
  cap, a null/deleted edit gap, or a checkbox tick that GitHub does not record
  as an edit. In the accepted snapshot the 14 incomplete bodies break down as
  two at the cap (#2658, #22043), nine with gaps, and three checkbox-only
  differences (#3347, #3611, #3943); the statuses themselves are correct.
- Verification is a live spot check, not a claim that upstream cannot change
  after ingestion. A mismatch is reported for investigation.
- The initial repository allow-list defaults to `astral-sh/uv` unless
  `ISSUESENSE_ALLOWED_REPOSITORIES` is changed.
