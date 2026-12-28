# Install IssueSense

These steps go from an empty folder to a working local page on macOS or Linux.
Run every command from the IssueSense repository root. The default local
address is <http://127.0.0.1:8010/>.

## 1. Tools

You need:

- Python 3.12, installed through [uv](https://docs.astral.sh/uv/). Install uv:
  `curl -LsSf https://astral.sh/uv/install.sh | sh`, then open a new terminal.
- Git, to get the files.
- Docker with Docker Compose: Docker Desktop on macOS, or Docker Engine with the
  Compose plugin on Linux.
- A GitHub token that can read the public repositories you import. Either run
  `gh auth login` or export `GITHUB_TOKEN` for the commands that contact GitHub.

Check the tools with `uv --version`, `docker compose version` and `git --version`.

Put the repository into the empty folder, then enter it:

```bash
git clone https://github.com/KIMI-EHU25/issuesense.git
cd issuesense
```

If you already have the checkout, simply `cd` to its root.

If Docker runs through a named context (for example a Colima profile), list it
with `docker context ls` and export that name for the Docker commands:

```bash
export DOCKER_CONTEXT=<that-context-name>   # omit for Docker Desktop or a Linux service
```

Colima and similar tools see only some folders of a Mac. Keep the checkout below
your home folder; elsewhere the database starts without the second database
`issuesense_test`, which the tests need.

## 2. Database and settings

Copy the example environment file and edit `.env`:

```bash
cp .env.example .env
mkdir -p models
```

In `.env`:

- Set `ISSUESENSE_DB_PASSWORD` to a new local-only password.
- Set `ISSUESENSE_ALLOWED_REPOSITORIES=astral-sh/uv` for this walk-through.
  The example file lists uv and ruff; add ruff later only if you import it.
- Add the absolute model folder, for example
  `ISSUESENSE_MODELS_DIR=/absolute/path/to/issuesense/models`. This prints the
  line for your folder: `echo "ISSUESENSE_MODELS_DIR=$PWD/models"`.
- Keep `ISSUESENSE_DB_HOST=127.0.0.1` and `ISSUESENSE_DB_PORT=55432`.
- Never commit `.env`.

Start PostgreSQL and create the schema:

```bash
docker compose up -d --wait
uv sync --frozen --extra dense
uv run alembic upgrade head
```

`--extra dense` adds the Python libraries for Semantic Search. If you only want
Keyword Search, `uv sync --frozen` is enough, but the Semantic Search model
cannot run without the extra.

The Compose file pins
`pgvector/pgvector:1.0.0-pg18-bookworm@sha256:a4ef0e037c156e06c65a59e5633ef42cb70bf7c4008a48b2d36ebad76aa34784`.
The database listens only on `127.0.0.1:55432` and its data is in the named
volume `issuesense_pgdata`.

## 3. First import of one repository

The first commands contact GitHub. The page itself never uses your token.

```bash
uv run issuesense ingest astral-sh/uv --full
uv run issuesense index astral-sh/uv
```

`ingest` stores the issues and their history. For the 9,564 issues of uv it took
8 to 15 minutes on 28 December 2026. It prints nothing until it is done;
`uv run issuesense status` in a second terminal shows how far it is. It is
limited by GitHub's API quotas; if it is interrupted, run the same command again
to resume. `index` builds the local Keyword Search index; from here on Keyword
Search can be used.

`WARNING: Retrying GitHub request` is normal on an unstable network, also many
times in one run. The command ends with an error if the retries do not help.

For Semantic Search, download the pinned model and build the dense vectors:

```bash
uv run python -m issuesense.embeddings download
uv run python -m issuesense.embeddings build astral-sh/uv
```

`download` names the model and its size and asks before it starts; answer `y`,
or add `--yes`. The download is **98.9 MB** for the six pinned files, plus the
Python libraries installed with the `dense` extra. It goes to the `ISSUESENSE_MODELS_DIR` folder.
Building the uv vectors from a fresh import takes about **4 minutes on a Mac
GPU** (MPS) and about **18 minutes on a processor** (CPU) of the same computer. A
small machine is slower: with two processors and no GPU the uv vectors took **67
and 92 minutes** in two runs. After the last `embedded` line the vectors are saved;
that took another 2 to 3 minutes there, without output. The default `--device auto`
prefers the Mac GPU; pass `--device cpu` or set `ISSUESENSE_DENSE_DEVICE=cpu` to
force CPU.

Last, fetch the resolution evidence:

```bash
uv run python -m issuesense.evidence fetch astral-sh/uv
```

It stores linked pull requests, comments and GitHub's state and duplicate links.
For all issues of uv it takes **75 to 85 minutes**, prints its progress and can be
resumed. You do not have to wait: start the page (section 4) in a second terminal
and search meanwhile. Issues without fetched evidence show "Evidence not checked".
Options such as `--limit` and `--refresh` are listed by
`uv run python -m issuesense.evidence fetch --help`.

## 4. Start the page

```bash
uv run python -m issuesense.api
```

Open <http://127.0.0.1:8010/> in a browser. Press Ctrl+C in the terminal to
stop it. If the model or dense index is missing, Semantic Search is shown as not
available and Keyword Search still works; the page names the reason. The page can
be opened before the model is loaded: Semantic Search reports `loading` while the
model loads and can be used after readiness says `ready`.

Useful checks:

```bash
uv run python -m issuesense.embeddings status
curl -s http://127.0.0.1:8010/health/ready
```

`/health/ready` returns 200 when the database works and every configured
repository has at least one ready method. The state of each method is still
shown in its `indexes` list.

## 5. Update an imported repository

After issues change or an upstream repository changes, refresh everything for
one repository in one command:

```bash
uv run issuesense update astral-sh/uv
```

It runs the steps in this order: issues, Keyword Search index, Semantic Search
vectors, then evidence. Each step prints its own counts and seconds. If a step
fails, the message names what completed, says which search is usable, and
leaves the database intact so the completed steps can be repeated. Run the same
command again after fixing the cause. It needs the same GitHub token as
`ingest`, and the model and `dense` libraries for the vector step.

The individual commands are still available if you need one step only:
`uv run issuesense ingest astral-sh/uv`, `uv run issuesense index astral-sh/uv`,
`uv run python -m issuesense.embeddings build astral-sh/uv`, and
`uv run python -m issuesense.evidence fetch astral-sh/uv`. `ingest` is incremental
when no `--full` is given.

When the Python dependencies change, run `uv sync --frozen --extra dense` again
and `uv run alembic upgrade head`. The running page does not need a restart to
see a database or index that becomes ready later, but restart it after code
changes.

## 6. Uninstall

Stop the page with Ctrl+C. The following removes local data; use it only when
you want to delete the imported issues, indexes and model folder:

```bash
docker compose down -v --rmi all   # deletes the database volume and the PostgreSQL image
rm -rf .venv data models indexes runs
rm -f .env
```

Leave out `--rmi all` to keep the image. On Linux or Docker Desktop, omit the
Docker context variable. uv keeps downloaded packages (about 0.8 GB on a Mac) in
its own cache for all projects; `uv cache clean` empties it. The Python 3.12 that
uv may have installed is also shared; `uv python uninstall 3.12` removes it.
Finally, delete the checkout folder itself.

## Common errors

| What you see | What it means | What to do |
| --- | --- | --- |
| `error: ISSUESENSE_DB_PASSWORD is required; copy .env.example to .env` | There is no usable `.env` (or the password line is empty). | `cp .env.example .env` and set `ISSUESENSE_DB_PASSWORD`. |
| `failed to connect to the docker API at unix:///var/run/docker.sock` or a context error | Docker is not running, or the wrong context is selected. | Start Docker Desktop (or the Colima profile) and export the matching `DOCKER_CONTEXT`. |
| `error: database operation failed (InterfaceError)` | PostgreSQL is stopped, or the port in `.env` is wrong. | `docker compose up -d --wait`. |
| `error: database operation failed (ProgrammingError, SQLSTATE 42P01)` | The database has no tables yet. | `uv run alembic upgrade head`. |
| `error: database operation failed (ProgrammingError, SQLSTATE 28P01)` | The password in `.env` is not the one that the database was created with. | Put the first password back into `.env`; a new one there does not change the database. |
| `error: GitHub authentication is unavailable; set GITHUB_TOKEN or run gh auth login` | No token was found for the import or evidence fetch. | Run `gh auth login`, or export a token that can read the repository. |
| `error: ISSUESENSE_MODELS_DIR is not configured; pass --models-dir or set it` | The model folder is not in the environment or `.env`. | Add the absolute `ISSUESENSE_MODELS_DIR=...` line to `.env`. |
| `error: model directory is missing` | The model has not been downloaded to that folder. | Run `uv run python -m issuesense.embeddings download`. |
| `error: existing model file does not match the pinned size/SHA-256: ...`, `error: model directory does not contain exactly the pinned files`, `error: model file size mismatch` or `error: model file hash mismatch` | A model file is damaged, missing or not part of the model. | Delete the `granite-embedding-small-english-r2` folder in the model folder and run the download again. |
| `Not available (model missing)` in the page | No usable model; Keyword Search is still available. | Download the model and run `uv run python -m issuesense.embeddings build astral-sh/uv`. |
| `Resolution evidence is not enabled for this repository.` in the page | No evidence was fetched for the issues in this result, or the repository is not `astral-sh/uv` or `astral-sh/ruff`: only for these two the evidence was checked and is shown. | For uv or ruff, run `uv run python -m issuesense.evidence fetch` with the repository name. |
| `Could not reach the local API. Is the server running on 127.0.0.1:8010?` | The page is open but `uv run python -m issuesense.api` is not running. | Start the server from the repository root and reload the page. |

If the page says a query or index is unavailable, read its error code and the
next line; `uv run python -m issuesense.embeddings status` shows model and dense
index states, and `/health/ready` shows the state of every method.

## Where this was checked

| Where | What was run | Result |
| --- | --- | --- |
| macOS on Apple silicon | Clean-clone quick look; dependency sync with and without `dense`; lint, format, mypy, Alembic and Python tests; page install, type checks, tests, build-equality and licence check; `index`, embeddings status and download verification, evidence show, API start | checked |
| macOS on Apple silicon, from an empty folder on 28 December 2026 | Sections 1 to 4 with a new database, empty package caches and a real import of 9,564 uv issues; both search methods, issue view and evidence; stop, start and the same searches again; a search with the database stopped | checked; the same 50 results after the restart for 25 queries with each method; the error did not repeat the query |
| Linux ARM64 without GPU (container, 2 processors, 4 GB memory) | Dependency sync, model download, keyword index and vectors for all 8,540 issues of `astral-sh/ruff` from nothing, API start, 227 searches over HTTP | checked; the first ten results equal those on macOS in all 227 searches |
| Linux x86-64 without GPU (Ubuntu machine hosted by GitHub, 2 processors, 8 GB memory), two runs from an empty folder on 28 December 2026 | Sections 2 to 4 with a new database and a real import of 9,564 uv issues; evidence of 200 issues; model download, vectors, both search methods; stop, start and the same searches again; a search with the database stopped | checked; both runs built the vector index with the same pinned model and configuration; for five test queries with each method the first result was the same after the restart, in both runs and on macOS; the error did not repeat the query. Not run there: the evidence of all issues and the page in a browser |
| Everything else, such as Windows or an NVIDIA GPU | — | not checked |

In the installation from an empty folder both search methods were ready after about
20 minutes; the evidence needed another 75. A search for 10 results took 0.12
seconds (Semantic Search) and 0.07 seconds (Keyword Search), median of 25 searches
each, evidence included; for the 50 results that the page asks for it was about
0.2 and 0.13 seconds. The server used about 0.7 GB of memory. The Python packages took 820 MB
of disk, the PostgreSQL image 680 MB, the database 200 MB, the model 95 MB,
indexes and vectors 30 MB.

On the x86-64 machines the import took 8 and 9 minutes, the vectors 67 and 92. A
search took 0.17 to 0.21 seconds (Semantic Search) and 0.02 seconds (Keyword
Search), medians of 25 searches each, without evidence. The Python packages took
1.2 GB of disk.

In the ARM64 container a search took 0.15 seconds (median); 95% of the searches
took less than 0.27 seconds. The container used at most 2.5 GB of memory, without
the database. The issues and the evidence were copied from a prepared database;
the import from GitHub was not run there.
