# IssueSense local API and page (contract v1)

The local API is the only supported way to read the search index, the issue
tables and evidence. It listens on `127.0.0.1:8010` only and serves the built
page at `/`.

## Start

```bash
# Repository root, environment from .env. Starts API + built page.
uv run python -m issuesense.api

# Development page (separate terminal, API stays on 127.0.0.1:8010)
cd frontend
npm ci
npm run dev          # http://127.0.0.1:5183
```

`npm run build` rebuilds the page into `src/issuesense/api/static`, which is
the directory `uv run python -m issuesense.api` serves. The committed build
means the Python command alone is enough after `uv sync --frozen`.

The server never touches the database at construction time. `/health/ready`
reports a missing database or index and later requests retry, so a database
that comes back is picked up without a restart. A built index is loaded and
validated once per repository.

## Endpoints

| Method | Path | Success body |
| --- | --- | --- |
| POST | `/api/v1/search` | `SearchResponse` |
| GET | `/api/v1/repositories` | JSON array of `RepositorySummary` |
| GET | `/api/v1/issues/{owner}/{repo}/{number}` | `IssueDetail` |
| GET | `/api/v1/issues/{owner}/{repo}/{number}/evidence` | `IssueEvidence` |
| GET | `/health/live` | `{"api_version":"v1","status":"live"}` |
| GET | `/health/ready` | `ReadinessResponse` (HTTP 200 when ready, 503 otherwise) |
| GET | `/` | built HTML page |

Contract models come from `src/issuesense/contracts.py` and
`docs/contracts/v1.schema.json`. There is no wrapper model for the repository
array, no contract type for liveness, and no contract model for HTML.
`/health/ready` is a readiness report rather than an error: when it is not
ready, the HTTP status is 503 and the body is still a `ReadinessResponse`.

### POST /api/v1/search

Body: a JSON `SearchRequest`.

```json
{"repository": "astral-sh/uv", "query": "permission denied", "limit": 10}
```

`limit` defaults to 10 (range 1-50); `retriever` is optional (`bm25`, `dense`
or `hybrid`). The query is limited to 20,000 characters. Query text is never
put in a URL, an error answer, a log record or a timing field.

The service does, in this order: the retriever, one `IssueRepository.get_many`
query for all ranked node IDs, then one `EvidenceProvider.get_many` batch.
The retriever's rank and order are copied unchanged. Scores are never part of
the response.

- When the request names a retriever, that retriever is used or the request
  fails with the matching 503 code. There is no silent replacement.
- Without a named retriever the configured default is tried. If it is not
  ready and BM25 is ready, BM25 is used and `RetrieverUse` has
  `requested: null`, `used: "bm25"` and `fallback_reason` set to the default's
  `IndexStatus`.
- A retriever name that is not a contract enum value is `invalid_request`.
  A valid name that is not registered is `model_missing`.
- `evidence_available` is true only when a provider was present, returned one
  entry for every requested node ID and at least one result had `complete` or
  `incomplete` evidence (an empty result list reflects provider presence).
  If the provider is absent, raises, misses an ID or returns only
  `not_fetched`/`failed` evidence, results are still returned,
  `evidence_available` is false and each affected issue has
  `availability: "not_fetched"` and the label `not_checked`
  ("Evidence not checked"). No invented evidence is added.
- `is_fixture` is true when the service is explicitly marked as fixture data
  or any collaborator is a test double. The production wiring returns false.

`python -m issuesense.api` passes the stored evidence (`StoredEvidenceProvider`).
An issue shows "Evidence not checked" until `python -m issuesense.evidence fetch`
has read it, and always in a repository without an audited evidence set; see
[evidence.md](evidence.md).

### GET /api/v1/issues/{owner}/{repo}/{number}

Returns `IssueDetail` with a summary, the stored body as plain text and
`body_truncated`. `body_truncated` is true when the stored snapshot is marked
incomplete (`details_complete` false, or `body_recovery` is `incomplete` or
`unavailable`). The API does not cut a body itself.

### GET /api/v1/issues/{owner}/{repo}/{number}/evidence

Calls the configured evidence provider for the issue's node ID. With no
provider it returns `availability: "not_fetched"` and label `not_checked`.
If the provider raises at request time the endpoint returns 200 with
`availability: "failed"` and label `not_checked`; the provider's exception text
is never returned. Missing repositories and issues are still the 404 errors
below.

### GET /health/ready

`ReadinessResponse` has `database`, `ready`, and one `IndexReadiness` for every
configured repository and registered retriever. `ready` is true only when the
database answers and every configured repository has at least one method whose
index is `ready`. The state of each method remains listed: a ready Keyword
Search makes the application ready while Semantic Search reports
`model_missing`, and a repository with no ready method makes it not ready. A
valid manifest that has not yet been verified against the data is only
`loading`. If the database is later lost, `database` becomes false, a verified
Keyword Search index stays `ready` and Semantic Search is reported as `loading`
until the database answers again. HTTP status is 503 while not ready.

## Errors

Every error answer is an `ErrorResponse`:

```json
{
  "api_version": "v1",
  "error": {"code": "index_missing", "message": "...", "request_id": "..."}
}
```

| Code | HTTP |
| --- | --- |
| `invalid_request` | 422 |
| `empty_query` | 422 |
| `query_too_long` | 413 |
| `repository_not_found` | 404 |
| `issue_not_found` | 404 |
| `index_missing` | 503 |
| `index_incompatible` | 503 |
| `index_loading` | 503 |
| `model_missing` | 503 |
| `database_unavailable` | 503 |
| `internal_error` | 500 |

Messages are fixed strings. FastAPI validation errors, malformed JSON, wrong
content types, unknown fields, bad limits, extra query parameters in an object
and unknown routes all become `invalid_request` without echoing the input.
The host guard also uses `invalid_request`; the body-too-large guard uses
`query_too_long` with the message "The request body is too large.".

An empty or whitespace-only query is `empty_query`. A query of exactly 20,000
characters is accepted; 20,001 characters is `query_too_long`. Issue numbers
that are not positive decimal integers are `invalid_request`; a positive
number that is not stored is `issue_not_found`. A valid slug that is not stored
is `repository_not_found`.

## Local-only access and headers

- The server binds `127.0.0.1:8010` explicitly.
- A request is accepted only when the `Host` header names `127.0.0.1` or
  `localhost` (an optional numeric port is allowed). Anything else gets a 422
  `invalid_request` before routing.
- CORS allows only `http://127.0.0.1:5183` and `http://localhost:5183`, with
  `GET, POST` and `Content-Type`; credentials are not allowed. No other origin
  gets an `Access-Control-Allow-Origin` header.
- The request body is capped at 200 KiB (204,800 bytes) before JSON parsing.
  `Content-Length` is checked first; a streamed body is counted while read.
- Every response, including errors, has `X-Request-ID`; `ErrorResponse` also
  carries that ID in its body.
- Every response has `Content-Security-Policy` with `script-src 'self'` and
  no inline/eval permission, plus `X-Content-Type-Options: nosniff`,
  `Referrer-Policy: no-referrer` and `X-Frame-Options: DENY`.
- FastAPI's interactive docs are disabled so no remote Swagger scripts are
  loaded.
- Uvicorn access logs are disabled. Unexpected exception logging contains the
  request ID and exception type only, never the message (which could contain
  user text).

## Page (`frontend/`)

React + TypeScript + Vite, development port 5183. The page uses the generated
`src/contracts.ts` types from the frozen schema (`npm run generate:types`),
and `src/labels.json` is checked against `LABEL_TEXT` by a Python test.

The page offers repository choice (astral-sh/uv is selected by default when it
is stored, otherwise the first stored repository), a large query field and a
Search button; Ctrl+Enter and Cmd+Enter submit. The first visit shows three
example problems that can be clicked to search. After a search the result
region is scrolled into view and receives focus, and the query field is compact
until it is focused again.

The page requests the 50 best results and shows 10 per page. Filters over those
loaded results cover state, evidence label, issue label and created date; each
filter option shows how many results it would leave, the summary shows the
current count, and one Clear filters button removes them all. The page states
"Filters apply to the 50 best results." Typing and filtering are local and do
not call the network.

If `/health/ready` lists both dense and BM25 for the selected repository, a
Search method group has two choices with fixed descriptions:
Semantic Search (dense) — "Describe the problem in your own words."; Keyword
Search (bm25) — "Search using error codes, identifiers or specific technical
terms." The fixed hint reads "For exact error codes or option names, try Keyword
Search." A choice that is loading, missing its model or index, or incompatible
is disabled and shows "Not available (reason)"; Keyword Search remains offered.
If only BM25 exists, no method control is shown.
When Semantic Search is listed and ready, its choice carries a `Default` badge
before the user chooses; this marks the server default without sending a method.

Until the user chooses, a search sends no method; the server uses its default
(Semantic Search when it is ready) and the result note shows the retriever it
actually used (for example "Retriever used: dense (Semantic Search)"). After a
choice the page sends that method on every search and remembers the method name
in sessionStorage (never the query); changing the method keeps the query and
searches again. The page never chooses from query text. If the server uses a
different method than the choice or expected default, the note says so. A user
choice reads "You chose Keyword Search."; a replacement reads "Semantic Search
was not available (reason). These are Keyword Search results." A provider
fallback also keeps its explicit fallback line.

Each result is short at first: rank, title, state with reason, the opened date
and one line of best evidence (closing merged PR, team fix reference, workaround,
explanation, declined, duplicate, related PR, in that order). The rest opens on
demand from a keyboard-reachable Details button: issue labels, full resolution
labels, evidence items and the GitHub link. Pull requests show repository,
number and merged / closed-without-merge / open state; the first five changed
files are shown and "and N more files" opens the full list. The closing PR line
reads "Closed by PR #1649 (merged)" and the related line reads "Related PR
#4366 (merged)"; the repository is named only when the PR is from another
repository. After a state-only line such as "Closed without verified fix", the
beginning of the newest comment is shown below it as a source finding:
`Latest comment · 2025-04-04 · "..." · View on GitHub`. The label is "Recent
comment" instead when evidence availability is not complete. The newest comment
is chosen by date, with ties by the higher node ID as in the server, never by kind or role. The line has no
author name and carries "..." when the comment text is cut. It is not shown
under a PR or duplicate result. Comments show one byline, "Comment · GitHub
role: member · 2025-04-04", the excerpt and a source link; duplicate links are
displayed too.
A cut evidence list or changed-file list says so explicitly. "Evidence not checked" is
shown once for `not_fetched` and does not imply that no resolution exists. When
no loaded result has checked evidence, one message above the results reads
"Resolution evidence is not enabled for this repository." It is not
repeated for each result and does not mean that no solution exists. The
`complete` evidence state reads "All linked pull requests and comments were
read."

`is_fixture` shows a clear "Test data" banner. The used retriever is shown,
and a fallback names the unavailable default state. Issue text is rendered as
React text (never HTML); an `<a>` is created only for parsed
`https://github.com/` URLs, always with `target="_blank"` and
`rel="noopener noreferrer"`. Anything else (including `javascript:` URLs)
stays text. Backtick-delimited inline code in issue titles and comment excerpts
is rendered as React `<code>` text nodes, without inserting HTML; fenced code in
the issue body becomes code blocks. No scores or percentages are shown, and
"Fixed" is not used as a status wording.

The Issue view button changes the address to
`#/issue/owner/repo/number` without putting query text in the address or browser
storage. Browser back, forward and reload work; the issue view loads
`/api/v1/issues/...` and its `/evidence` endpoint, shows the title, state, dates,
labels, body as plain text with fenced code blocks, all evidence, the GitHub
link and a Copy GitHub link button. The body parser only creates text and code
elements; no HTML from issue text is inserted. The result area is a labelled
live region (`aria-live="polite"`) with a `role="status"` line, and every input
has a label.

The page uses one system font stack, one accent colour, system light/dark
colours, `prefers-reduced-motion`-aware short transitions, visible focus and a
single-column narrow layout with no sideways scrolling at 375 px or at 200%
zoom. `axe-core` runs in the page tests (development dependency only;
MPL-2.0); real Chrome checks run it with colour contrast enabled in light and
dark. The built JS/CSS/HTML total is checked to be under 300 KB gzip-compressed.

## Using other retrievers or evidence

`create_app(settings, engine=..., retrievers={RetrieverName: retriever},
default_retriever=..., evidence_provider=..., is_fixture=False)` accepts any
contract `Retriever` and `EvidenceProvider`. `DefaultSearchService` is also
constructed with the same collaborators and optional `fallback_retriever`. The
BM25 adapter lives in `src/issuesense/retrieval/bm25.py`; it is a thin wrapper
around the BM25 index and reads no evidence. The real application is put together
in `src/issuesense/api/__main__.py`.

## Checks

```bash
uv sync --frozen
uv run ruff check . && uv run ruff format --check . && uv run mypy
uv run alembic upgrade head && uv run alembic check
uv run pytest -q

cd frontend
npm ci
npm run typecheck
npm test
npm run build
npm run verify:types
```

Frontend package licences are listed in `frontend/LICENSES.md` (generated by
`npm run licenses` from the pinned lock file).
