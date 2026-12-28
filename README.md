# IssueSense

IssueSense is a local developer tool for finding historical GitHub issues that
look like the problem you are facing, and for seeing what the project recorded
about their resolution. It searches issues you have imported into a local
database and links every claim to its GitHub source. It does not call a remote
search service and it never turns a guess into a status: “closed without
verified fix” is different from “closed by a merged pull request”, and neither
proves that the problem is gone.

![Results of the search “uv cannot find Python when creating a virtual environment”](docs/screenshots/results.png)

## Quick look — invented data

You need [uv](https://docs.astral.sh/uv/) and the repository checkout. From the
repository root, run:

```bash
uv run python -m issuesense.api.demo
```

Open <http://127.0.0.1:8010/>. This starts the real page with a small invented
data set. Every search shows the same seven invented results and says **Test
data**: this is a look at the page, not at the quality of the search.
It does not need a PostgreSQL database, a GitHub token, a model download or a
Hugging Face connection; it uses an in-memory placeholder for the readiness
check. The first `uv run` may install Python packages, so allow about a minute.
Press Ctrl+C in the terminal to stop it.

## Full installation

The complete steps for macOS and Linux — tools, database, GitHub token, model,
first import of `astral-sh/uv`, starting the page, updates and uninstall — are
in [docs/install.md](docs/install.md). In short:

```bash
cp .env.example .env             # then edit the password and model folder
uv sync --frozen --extra dense
docker compose up -d --wait
uv run alembic upgrade head
```

Then follow [docs/install.md](docs/install.md) for the GitHub token and the
first import. Keyword Search needs only the local database and its BM25 index.
Semantic Search also needs the pinned model (98.9 MB) and its dense index.

## Daily use

Start the page and API from the repository root:

```bash
uv run python -m issuesense.api
```

Open <http://127.0.0.1:8010/>. The server binds only to the loopback address.
Choose a repository, paste a problem description or long error message, and
search. The query field accepts up to 20,000 characters; Ctrl+Enter
(Cmd+Enter on a Mac) submits. The page asks for 50 results and
shows ten at a time. Filters over those loaded results cover state, evidence
label, issue label and creation date. They work locally and do not call the
API again.

Two search methods are offered when the readiness report lists both:

- **Semantic Search** (dense) — “Describe the problem in your own words.”
- **Keyword Search** (BM25) — “Search using error codes, identifiers or
  specific technical terms.”

Semantic Search is the default when it is ready and is marked **Default** in
the form. Until you choose, the page sends no method and the server uses its
default; the result note says which method actually ran. Without a model,
Semantic Search is shown as not available with the reason and Keyword Search
still works. Choosing a method keeps the query, searches again, and is
remembered for that browser session.

Other useful commands:

```bash
# refresh issues, the Keyword Search index, Semantic Search vectors and evidence
uv run issuesense update astral-sh/uv

# ingest new or changed issues again
uv run issuesense ingest astral-sh/uv

# rebuild the Keyword Search index after issues change
uv run issuesense index astral-sh/uv

# fetch or refresh resolution evidence (see docs/evidence.md)
uv run python -m issuesense.evidence fetch astral-sh/uv

# rebuild Semantic Search vectors after issues change
uv run python -m issuesense.embeddings build astral-sh/uv

# show local counts and the latest import run
uv run issuesense status

# re-fetch and compare a small sample of stored issues
uv run issuesense verify astral-sh/uv

# show model and dense-index readiness
uv run python -m issuesense.embeddings status
```

The HTTP interface that the page uses is described in [docs/api.md](docs/api.md).

The page has three main screens:

| Search | Issue view |
| --- | --- |
| ![The search form](docs/screenshots/search.png) | ![The issue view with title, state, labels and text](docs/screenshots/issue-view.png) |

Results are short at first: rank, title, state, date and one evidence line.
A state-only line such as “Closed without verified fix” adds the newest comment
with its date, a quoted beginning and a “View on GitHub” source link.
The details button opens the issue labels, evidence items, changed files
and GitHub links. The Issue view has its own address
(`#/issue/astral-sh/uv/…`) and survives back, forward and reload. In the detail
list, pull requests show their repository, number and state; up to five changed
files are shown first and “and N more files” opens the rest. Comments show a
line with their GitHub role and date, excerpt and a source link. A cut list or
an unchecked evidence state is stated explicitly.

## What the labels mean

The full definitions — what each label says and does not say — are in
[docs/evidence.md](docs/evidence.md). In this Beta, comment classification
labels are switched off: comments remain visible as source links, but a
resolution label comes only from GitHub's own issue records and links. A
closed issue is not a “fixed” issue, and a merged pull request is not proof
that it fixes the reported problem.

The page never shows scores or percentages. `Closed without verified fix` and
`Open, no resolution evidence found` are shown as prominently as
`Closed by PR #1649 (merged)`. If no loaded result has checked evidence, the
page says once above the results: “Resolution evidence is not enabled
for this repository.” This is also shown while the evidence has not been fetched
yet.

## Evaluation results

The final evaluation used 322 duplicate reports from three repositories that
were not used to choose the search settings. A search counts as a hit if an
earlier issue of the same duplicate group is among the first five results. The
issues are searched with the text they had when the report was written.

| Query | Semantic Search (dense) | Keyword Search (BM25) | Difference | 95% interval |
| --- | ---: | ---: | ---: | --- |
| Title only (322), main comparison | **153** (47.5%) | 137 (42.5%) | +5.0 points | −0.6 to +10.4 |
| Title and description (321) | **191** (59.5%) | 130 (40.5%) | +19.0 points | +13.2 to +24.8 |

Semantic Search stays the default by a rule that was written before the data
were fetched. The interval of the main comparison includes zero: with titles
alone the evaluation shows no clear difference, and it does not prove that both
methods are equally good. The second row is supporting evidence only.

| Title only, hits | Semantic Search (dense) | Keyword Search (BM25) |
| --- | ---: | ---: |
| `microsoft/playwright` (113) | 58 | 51 |
| `pydantic/pydantic` (106) | 51 | 51 |
| `vitejs/vite` (103) | 44 | 35 |

For long error messages, Keyword Search found more: 19 of 50, against 15 of 50
for Semantic Search. 36 of these 50 come from pydantic, and so does the whole
difference; it may not hold for other repositories. If you paste an error
message, try both.

All figures, the method, and an earlier attempt that had to be repeated before
any scoring are described in
[docs/evaluation/final-evaluation.md](docs/evaluation/final-evaluation.md).

On the two development repositories, `astral-sh/uv` and `astral-sh/ruff`, the
first correct issue was among the first five results in 199 of 439 cases for
Semantic Search and 176 for Keyword Search (uv 104 and 82, ruff 95 and 94), and
for 12 and 14 of 35 long error messages. The settings were chosen on these data.

## Limits

- The numbers cover five repositories, all of them developer tools. Other
  repositories need to be added to the allow-list and imported; their search
  quality is not measured here.
- The evaluation counts only issues that GitHub links as duplicates. A similar
  issue without such a link counts as a miss.
- Evidence is stored only for issues already imported. Both `astral-sh/uv` and
  `astral-sh/ruff` have an audited evidence set. The audit is a sample: two AI
  agents judged 220 claims separately against GitHub. The project owner then
  checked ten of them; this is a spot check, not an independent review. See
  [docs/evidence.md](docs/evidence.md) for the sample and its limits; it is not
  a precision for all labels.
- Search uses the stored current title/body snapshot. It is not a live GitHub
  search. Re-import issues, rebuild the indexes and refresh evidence to see
  later changes.
- Evidence lists can be cut: at most eight items and 400 characters per comment
  excerpt are shown, and the page says when a list was cut.
- Text written by people is stored and shown as it is. It can contain names, user
  names and other personal information. Apart from this text, the page shows a
  comment author only by the GitHub role at fetch time and by whether that person
  opened the issue. [Privacy](#privacy) lists what is read and what is stored.
- The evidence rules are heuristics on stored text, not a model or a verdict.
  Read the linked sources before treating an issue as a fix.
- Hybrid retrieval is not offered by the page; it remains an evaluation tool.

## Privacy

Everything runs locally: the PostgreSQL database, model files, indexes, search
and the page are on your machine, and the server listens only on `127.0.0.1`.
Queries are not logged: API access logs are off, query text is not put in a URL,
error answer or timing field, and the page keeps only the chosen search-method
name in browser session storage. No analytics or remote fonts are loaded.

What leaves your machine:

- **GitHub.** `issuesense ingest` reads the repositories you name: issue titles
  and bodies (including text history), state, labels, dates, events and
  duplicate links. `uv run python -m issuesense.evidence fetch` reads comments,
  linked pull-request metadata and changed file paths. `issuesense verify`
  re-fetches a small sample. A GitHub token is used only for these requests; it
  is read into memory, not logged or stored.
- **Hugging Face.** `uv run python -m issuesense.embeddings download` downloads
  the one pinned `ibm-granite/granite-embedding-small-english-r2` revision
  (98.9 MB) into your model folder. No issue text or query is sent there, and
  the model is loaded offline. No other network service is contacted by the
  page or the API.

What is read and stored about people on GitHub:

- **Read for a moment, not stored.** The import, and `verify`, request the login
  of the issue author and of the accounts that closed an issue or marked or
  unmarked it as a duplicate. They are compared in memory to tell whether a
  duplicate link was recorded by the issue author, another user, a bot or an
  unknown account. The evidence fetch requests no logins. It requests the GitHub
  account IDs of issue and comment authors, and compares them in memory to tell
  whether a commenter opened the issue.
- **Stored as separate fields.** Only the results: who recorded a duplicate link
  (one of the four roles above) and, for each comment, GitHub's author role, the
  kind of account (user, bot or deleted) and whether the commenter opened the
  issue. There is no field for the login or account ID of an author. Repository
  names are stored with their owner.
- **Stored inside text.** Issue titles and bodies with their earlier versions,
  comments, pull-request titles and file paths are stored as written. They can
  contain names, user names, email addresses or other personal information.
- **Not requested.** Email addresses, avatars and profile pages of accounts.

Local `.env` is private and must not be committed.

## Licence

IssueSense is licensed under the [Apache License 2.0](LICENSE).

The licence covers the code and documentation of this project. It does not cover:

- **Issue text.** Issues, comments and pull requests that you import, and the
  examples visible in the screenshots, belong to their authors. No imported
  issue collection is part of this repository.
- **Models.** The Semantic Search model is downloaded from Hugging Face and has
  its own licence (Apache-2.0 for the default model); see
  [docs/retrieval.md](docs/retrieval.md).
- **Other packages.** Python packages are installed from their own sources. The
  licence texts of the packages inside the built page are in
  [THIRD_PARTY_LICENSES.txt](src/issuesense/api/static/THIRD_PARTY_LICENSES.txt).
