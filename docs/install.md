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
git clone <repository-url> issuesense
cd issuesense
```

If you already have the checkout, simply `cd` to its root.

If Docker runs through Colima or another named context, export that context for
the Docker commands. For the dedicated profile used here it is:

```bash
export DOCKER_CONTEXT=colima-issuesense   # omit for Docker Desktop or a Linux service
```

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
- Add the absolute model folder, for example:
  `ISSUESENSE_MODELS_DIR=/absolute/path/to/issuesense/models`
  On macOS/Linux you can print the matching line with `pwd` and add it by hand.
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
uv run python -m issuesense.evidence fetch astral-sh/uv
```

`ingest` stores the issues and their history. It can be long and is limited by
GitHub's API quotas; if it is interrupted, run the same command again to
resume. `index` builds the local Keyword Search index. `evidence fetch` stores
linked pull requests, comments and GitHub's state and duplicate links; on a
first full uv import it takes about **70 minutes** and can be resumed. Options
such as `--limit` and `--refresh` are listed by
`uv run python -m issuesense.evidence fetch --help`.

For Semantic Search, download the pinned model and build the dense vectors:

```bash
uv run python -m issuesense.embeddings download
uv run python -m issuesense.embeddings build astral-sh/uv
```

The download is **98.9 MB** for the six pinned files, plus the Python libraries
installed with the `dense` extra. It goes to the `ISSUESENSE_MODELS_DIR` folder.
Building the uv vectors from a fresh import takes about **4 minutes on a Mac
GPU** (MPS) and about **18 minutes on a processor** (CPU). The default `--device
auto` prefers the Mac GPU; pass `--device cpu` or set `ISSUESENSE_DENSE_DEVICE=cpu`
to force CPU.

## 4. Start the page

```bash
uv run python -m issuesense.api
```

Open <http://127.0.0.1:8010/> in a browser. Press Ctrl+C in the terminal to
stop it. If the model or dense index is missing, Semantic Search is shown as not
available and Keyword Search still works; the page and server explain the
fallback. The page can be opened before the model is loaded: Semantic Search
reports `loading` while the model loads and can be used after readiness says
`ready`.

Useful checks:

```bash
uv run python -m issuesense.embeddings status
curl -s http://127.0.0.1:8010/health/ready
```

`/health/ready` returns 200 when the database works and every configured
repository has at least one ready method. The state of each method is still
shown in its `indexes` list.

## 5. Update an imported repository

<!-- UPDATE-PLACEHOLDER: replace this marker with the `issuesense update` command when it is available. -->

The single update command is not in this checkout yet. Until it lands, run the
individual steps instead:

```bash
uv run issuesense ingest astral-sh/uv
uv run issuesense index astral-sh/uv
uv run python -m issuesense.evidence fetch astral-sh/uv
uv run python -m issuesense.embeddings build astral-sh/uv
```

`ingest` is incremental when no `--full` is given. `index` and the embeddings
`build` reuse unchanged texts; `evidence fetch` selects issues without current
evidence or with newer source data.

When the Python dependencies change, run `uv sync --frozen --extra dense` again
and `uv run alembic upgrade head`. The running page does not need a restart to
see a database or index that becomes ready later, but restart it after code
changes.

## 6. Uninstall

Stop the page with Ctrl+C. The following removes local data; use it only when
you want to delete the imported issues, indexes and model folder:

```bash
docker compose down -v      # deletes the local PostgreSQL volume
rm -rf .venv data models indexes runs
rm -f .env
```

On Linux or Docker Desktop, omit the Docker context variable. Delete the image
too if it is no longer needed:
`docker image rm pgvector/pgvector:1.0.0-pg18-bookworm`.

## Common errors

| What you see | What it means | What to do |
| --- | --- | --- |
| `error: ISSUESENSE_DB_PASSWORD is required; copy .env.example to .env` | There is no usable `.env` (or the password line is empty). | `cp .env.example .env` and set `ISSUESENSE_DB_PASSWORD`. |
| `failed to connect to the docker API at unix:///var/run/docker.sock` or a context error | Docker is not running, or the wrong context is selected. | Start Docker Desktop (or the Colima profile) and export the matching `DOCKER_CONTEXT`. |
| `error: database operation failed (OperationalError)` | PostgreSQL is stopped or has no schema. | `docker compose up -d --wait`, then `uv run alembic upgrade head`. |
| `error: GitHub authentication is unavailable; set GITHUB_TOKEN or run gh auth login` | No token was found for the import or evidence fetch. | Run `gh auth login`, or export a token that can read the repository. |
| `error: ISSUESENSE_MODELS_DIR is not configured; pass --models-dir or set it` | The model folder is not in the environment or `.env`. | Add the absolute `ISSUESENSE_MODELS_DIR=...` line to `.env`. |
| `error: model directory is missing` | The model has not been downloaded to that folder. | Run `uv run python -m issuesense.embeddings download`. |
| `Not available (model missing)` in the page | No usable model; Keyword Search is still available. | Download the model and run `uv run python -m issuesense.embeddings build astral-sh/uv`. |
| `Could not reach the local API. Is the server running on 127.0.0.1:8010?` | The page is open but `uv run python -m issuesense.api` is not running. | Start the server from the repository root and reload the page. |

If the page says a query or index is unavailable, read its error code and the
next line; `uv run python -m issuesense.embeddings status` shows model and dense
index states, and `/health/ready` shows the state of every method.

## What was run in this checkout

On 2026-12-25, a fresh local clone with no `.env`, dependencies, data, model or
indexes was tested on macOS. `uv run python -m issuesense.api.demo` served the
invented page before any settings existed. After copying the sample settings
and a prepared local data set, `uv sync --frozen` and
`uv sync --frozen --extra dense` both passed ruff, format, mypy, Alembic and
all 433 Python tests. `uv run issuesense index`, `embeddings status`,
`embeddings download` (already present and verified), `evidence show`,
`issuesense status`, and the page's 81 tests, type checks, build-equality and
licence checks were also run. `docker compose config` was valid.

The complete fresh GitHub import, the ~70-minute evidence fetch, the vector
build and the Linux setup were not re-run in this pass (time, GitHub quota and
available hardware); the times above are the recorded measurements from the
development machine. Docker Compose was not started in the clone because it
would use the existing local database volume; the database-down behaviour was
checked separately with a disposable PostgreSQL container. Installing uv and
Docker themselves was not re-run because both were already installed.
