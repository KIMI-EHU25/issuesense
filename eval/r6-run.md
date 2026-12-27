# R6 final run — one command per step

Run from a clean worktree at the exact commit named by the signed protocol
freeze. Before step 0 a valid `eval/r6-protocol-freeze.json` (created
only by the Manager) must exist. No step before the final evaluation prints or
stores a rank or a hit. Test freeze records belong only in temporary folders.

Set these for this run only (environment only; never write them into `.env`):

```
export ISSUESENSE_DB_NAME=issuesense_r6
export ISSUESENSE_EVAL_DB_NAME=issuesense_r6
export ISSUESENSE_ALLOWED_REPOSITORIES=microsoft/playwright,vitejs/vite,pydantic/pydantic
export ISSUESENSE_DENSE_DEVICE=auto
```

Every step below refuses if both database names are not `issuesense_r6` or if a
final repository is outside the allowed three.

### Steps 0 to 3 with the launcher

One command runs the steps 0 to 3 in order, and after them the Manager's
separate check of the dataset (`--check`; the path of the dataset is added):

```
uv run python eval/r6_phase1.py start --repositories microsoft/playwright vitejs/vite pydantic/pydantic --protocol-freeze eval/r6-protocol-freeze.json --deviation docs/evaluation/r6-deviation-1.json --check "<command>"
```

Rules of the launcher:

- It starts only if the protocol freeze names the SHA-256 of `eval/r6_phase1.py`
  and the signed deviation record names the SHA-256 of the protocol freeze.
- Every step must end with exit code 0. Any other end stops the launcher, and no
  later step starts. Nothing is repeated.
- Exit code 75 has one meaning: the import itself has classified the interruption
  as a network pause, and the paused run and its position are stored and recorded.
  The launcher ends with 75, too. A person then runs the same command with
  `resume` instead of `start`.
- `resume` compares the protocol freeze, the database (name, number and server)
  and the stored position of every repository with the record of the pause. At any
  difference, a missing run, or another last event than a pause, it refuses. It
  continues the same import run at its last stored page. If GitHub did not answer
  before the first page of a repository, nothing of it is stored; its import then
  begins for the first time.
- No import begins a second time at its first issue. A page position that GitHub
  rejects is final here, although the product would restart its import.
- Only step 2 asks again by itself, up to 200 times and only after a network
  interruption, a rate limit or a server error; it keeps every answer.
- `runs/r6/acquisition.json` and `runs/r6/phase1.jsonl` hold times, run numbers,
  counts, hashes and exit codes, no text of an issue.

The single steps, as the launcher calls them:

### 0. Create the dedicated database and migrate it

```
uv run python eval/r6_db.py init
```

### 1. Acquisition

```
uv run python eval/r6_acquire.py start --repositories microsoft/playwright vitejs/vite pydantic/pydantic --protocol-freeze eval/r6-protocol-freeze.json
```

It needs an empty database. The UTC start and end are the start and end of the
completed full `sync_run` rows, which the dataset step reads.

### 2. Moved references (every old address)

```
uv run python eval/r6_reference_check.py --repositories microsoft/playwright vitejs/vite pydantic/pydantic --protocol-freeze eval/r6-protocol-freeze.json --output runs/r6/reference-confirmations.json
```

It skips answers that are already in that file. 404/410 is a definite answer
(`outcome: not_found`). The dataset builder refuses a file with an unanswered
address.

### 3. Dataset

```
uv run python eval/r6_dataset.py --repositories microsoft/playwright vitejs/vite pydantic/pydantic --name r6-final --output runs/r6/dataset.json --reference-confirmations runs/r6/reference-confirmations.json --protocol-freeze eval/r6-protocol-freeze.json
```

### 4. Vectors for both models, from an empty folder

```
uv run python eval/r6_build_vectors.py --dataset runs/r6/dataset.json --index-root runs/r6/dense --protocol-freeze eval/r6-protocol-freeze.json --stats-output runs/r6/vectors-stats.json
```

`r6_embed_new_texts.py` only adds new digests to already finished rehearsal
indices; it is not the from-nothing command. Step 4 builds dense 1 (granite)
and dense 3 (gte) at 2048 from an empty root. (An empty-folder probe on 20 uv
issues built 21 texts for both models.)

### 5. Dataset freeze (after acquisition and vectors; before any score)

The Manager checks the dataset hash, repository fingerprints, query/cluster
counts, exclusion accounting and acquisition times, then creates the record
with the format in `eval/r6_freeze.py`:

```
uv run python -c "import sys; sys.path.insert(0,'eval'); from pathlib import Path; import r6_freeze; r6_freeze.write_dataset_freeze(Path('runs/r6/dataset.json'), Path('eval/r6-protocol-freeze.json'), Path('eval/r6-dataset-freeze.json'))"
```

Validate both records before going on (no ranks printed):

```
uv run python -c "import sys; sys.path.insert(0,'eval'); from pathlib import Path; import r6_freeze; r=r6_freeze.validate_dataset_freeze(Path('runs/r6/dataset.json'),Path('eval/r6-dataset-freeze.json'),Path('eval/r6-protocol-freeze.json')); print('dataset freeze valid',r['dataset_sha256'])"
```

### 6. Evaluation (single pass; outputs only at the end)

```
uv run python eval/r6_evaluate.py --dataset runs/r6/dataset.json --index-root runs/r6/dense --output-dir runs/r6 --protocol-freeze eval/r6-protocol-freeze.json --dataset-freeze eval/r6-dataset-freeze.json
```

### 7. Decision (checks result↔dataset hash/repositories/counts and both records)

```
uv run python eval/r6_decide.py runs/r6/results.json --dataset runs/r6/dataset.json --protocol-freeze eval/r6-protocol-freeze.json --dataset-freeze eval/r6-dataset-freeze.json
```

### 8. CPU speed on Linux without a GPU, after the decision, own file

Two commands. The first runs on the evaluation computer, repeats the complete
freeze check, builds the keyword index `runs/r6/bm25`, writes the
`embedding_index` rows that the product retriever needs, refuses if that changes
a dataset fingerprint, and stores the hashes of all inputs in
`runs/r6/speed-identity.json`:

```
uv run python eval/r6_speed.py --step prepare --dataset runs/r6/dataset.json --results runs/r6/results.json --index-root runs/r6/dense --bm25-index-root runs/r6/bm25 --protocol-freeze eval/r6-protocol-freeze.json --dataset-freeze eval/r6-dataset-freeze.json --identity runs/r6/speed-identity.json
```

The second runs in a container and only measures. It refuses if one of the input
hashes is different. The worktree is mounted read-only, so the environment of the
evaluation computer is not touched; Linux has its own in `/tmp`. The library
versions that really ran are written into `runs/r6/speed.json`:

```
MODELS="$(uv run python -c 'from issuesense.embeddings.registry import get_models_dir; print(get_models_dir())')"
docker run --rm --network issuesense_default -v "$PWD":/work:ro -v "$PWD/runs/r6":/work/runs/r6 -v "$MODELS":/models:ro -w /work -e UV_PROJECT_ENVIRONMENT=/tmp/venv -e PYTHONPATH=/work/src -e PYTHONDONTWRITEBYTECODE=1 -e ISSUESENSE_DB_HOST=issuesense-postgres-1 -e ISSUESENSE_DB_PORT=5432 -e ISSUESENSE_DB_NAME -e ISSUESENSE_EVAL_DB_NAME -e ISSUESENSE_ALLOWED_REPOSITORIES -e ISSUESENSE_MODELS_DIR=/models -e ISSUESENSE_DENSE_DEVICE=cpu python:3.12-slim bash -c 'pip install -q uv && uv sync -q --frozen --extra dense --no-install-project && /tmp/venv/bin/python eval/r6_speed.py --step measure --dataset runs/r6/dataset.json --results runs/r6/results.json --index-root runs/r6/dense --bm25-index-root runs/r6/bm25 --protocol-freeze eval/r6-protocol-freeze.json --dataset-freeze eval/r6-dataset-freeze.json --identity runs/r6/speed-identity.json --output runs/r6/speed.json'
```

Both print times only. `results.json` is read and never written.

### 9. Report

Write the final report from the frozen `runs/r6/results.json`,
`runs/r6/per-query.jsonl`, the decision output and `runs/r6/speed.json` only
after step 6 completed. No ranking or hit may be printed or stored by any
earlier step.
