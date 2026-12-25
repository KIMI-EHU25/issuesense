# R6 final run — one command per step

Run from the `r2b-retrieval` worktree at the exact commit named by the signed
protocol freeze. Before step 1 a valid `eval/r6-protocol-freeze.json` (created
only by the Manager) must exist. No step before the final evaluation prints or
stores a rank or a hit. Test freeze records belong only in temporary folders.

Set once in the shell (not a step):

```
export ISSUESENSE_DENSE_DEVICE=auto
```

### 1. Acquisition (record each UTC start and end)

```
for r in microsoft/playwright vitejs/vite pydantic/pydantic; do uv run python -m issuesense ingest --full "$r"; done
```

The UTC start/end of each successful full acquisition are the `sync_run.started_at`
and `sync_run.finished_at` values (they are written by the command); the next
dataset step reads the latest completed full run for each repository.

### 2. Moved references (resumable; confirm every old address)

```
uv run python eval/r6_reference_check.py --repositories microsoft/playwright vitejs/vite pydantic/pydantic --protocol-freeze eval/r6-protocol-freeze.json --output runs/r6/reference-confirmations.json
```

Repeat the same command after a network/403/429/5xx stop: it skips answers
already in that file. 404/410 is a definite answer (`outcome: not_found`).
The dataset builder refuses a file with an unanswered address.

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
and dense 3 (gte) at 2048 from an empty root. (The one-time empty-folder probe
already run: 20 uv issues -> 21 texts, both models.)

### 5. Dataset freeze (after acquisition; before any score)

After checking the dataset hash, repository fingerprints, query/cluster counts,
acquisition times and exclusions, the Manager creates `eval/r6-dataset-freeze.json`
using the format in `eval/r6_freeze.py`. Then validate both records before
going on (one command; no ranks printed):

```
uv run python -c "import sys; sys.path.insert(0,'eval'); import json; from pathlib import Path; import r6_freeze; r=r6_freeze.validate_dataset_freeze(Path('runs/r6/dataset.json'),Path('eval/r6-dataset-freeze.json'),Path('eval/r6-protocol-freeze.json')); print('dataset freeze valid',r['dataset_sha256'])"
```

### 6. Evaluation (single pass; outputs only at the end)

```
uv run python eval/r6_evaluate.py --dataset runs/r6/dataset.json --index-root runs/r6/dense --output-dir runs/r6 --protocol-freeze eval/r6-protocol-freeze.json --dataset-freeze eval/r6-dataset-freeze.json
```

### 7. Decision (checks result↔dataset hash/repositories/counts and both records)

```
uv run python eval/r6_decide.py runs/r6/results.json --dataset runs/r6/dataset.json --protocol-freeze eval/r6-protocol-freeze.json --dataset-freeze eval/r6-dataset-freeze.json
```

### 8. Report

Write the final report from the frozen `runs/r6/results.json`,
`runs/r6/per-query.jsonl` and the decision output only after step 6 completed.
No ranking or hit may be printed or stored by any earlier step.
