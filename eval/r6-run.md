# R6 final run — one command per step

Run from the `r2b-retrieval` worktree at the exact commit named by the signed
protocol freeze. Before step 0 a valid `eval/r6-protocol-freeze.json` (created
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

### 0. Create the dedicated database and migrate it

```
uv run python eval/r6_db.py init
```

### 1. Acquisition (prints the UTC start and end and the counts)

```
uv run python eval/r6_acquire.py --repositories microsoft/playwright vitejs/vite pydantic/pydantic --protocol-freeze eval/r6-protocol-freeze.json
```

Rerun the same command after a network stop: the existing full import resumes.
The UTC start/end are also the latest completed full `sync_run` rows read by the
dataset step.

### 2. Moved references (resumable; every old address)

```
uv run python eval/r6_reference_check.py --repositories microsoft/playwright vitejs/vite pydantic/pydantic --protocol-freeze eval/r6-protocol-freeze.json --output runs/r6/reference-confirmations.json
```

Repeat after a network/403/429/5xx stop: it skips answers already in that file.
404/410 is a definite answer (`outcome: not_found`). The dataset builder refuses
a file with an unanswered address.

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

Run on a CPU-only Linux container (the same `python:3.12.13-slim` / Colima
pattern used by `eval/r2c_linux_*.py`), from the same worktree and with the
run's database env plus the container DB host. `r6_speed.py` builds its own
`runs/r6/bm25` keyword index, and creates only `embedding_index` rows
(dense 1 and dense 3, status ready, using the already finished
`runs/r6/dense` vectors) for the product retriever; it snapshots the dataset
fingerprints before and after, refuses if they differ, and records
`fingerprint_unchanged_after_speed_rows=true`. Issue/version/link tables and
the frozen dataset bytes are not edited. It prints times only and writes
`runs/r6/speed.json`; `results.json` is read but never rewritten.

```
MODELS_DIR=$(uv run python -c "from issuesense.embeddings.registry import get_models_dir; print(get_models_dir())"); docker run --rm --network host --add-host host.docker.internal:host-gateway -v "$PWD":/work -v "$MODELS_DIR":/models:ro -w /work -e ISSUESENSE_DB_HOST=host.docker.internal -e ISSUESENSE_DB_NAME=issuesense_r6 -e ISSUESENSE_EVAL_DB_NAME=issuesense_r6 -e ISSUESENSE_ALLOWED_REPOSITORIES=microsoft/playwright,vitejs/vite,pydantic/pydantic -e ISSUESENSE_MODELS_DIR=/models -e ISSUESENSE_DENSE_DEVICE=cpu python:3.12.13-slim bash -lc 'python -m pip install --quiet uv && uv sync --frozen --extra dense >/tmp/r6-speed-sync.log && uv run python eval/r6_speed.py --dataset runs/r6/dataset.json --results runs/r6/results.json --index-root runs/r6/dense --bm25-index-root runs/r6/bm25 --protocol-freeze eval/r6-protocol-freeze.json --dataset-freeze eval/r6-dataset-freeze.json --output runs/r6/speed.json'
```

The same command is used in the rehearsal (point 8) with the ruff test
database and `runs/r6-literal/dense`; the report records whether the runtime
identified itself as Linux and CPU. `results.json` is unchanged afterwards.

### 9. Report

Write the final report from the frozen `runs/r6/results.json`,
`runs/r6/per-query.jsonl`, the decision output and `runs/r6/speed.json` only
after step 6 completed. No ranking or hit may be printed or stored by any
earlier step.
