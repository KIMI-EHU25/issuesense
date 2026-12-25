"""R6a mutation evidence: restore after each break and run its targeted test."""

from __future__ import annotations

# ruff: noqa: E501
import argparse
import contextlib
import hashlib
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _drop_pyc(path: Path) -> None:
    with contextlib.suppress(OSError):
        Path(importlib.util.cache_from_source(str(path))).unlink()


M: list[tuple[str, str, str, str, str, str]] = [
    (
        "M01",
        "ties go to higher issue number",
        "src/issuesense/retrieval/dense.py",
        "        order = np.lexsort((state.numbers, -rounded))[:limit]\n",
        "        order = np.lexsort((-state.numbers, -rounded))[:limit]\n",
        "tests/test_dense_search.py::test_dense_search_ties_go_to_lower_issue_number",
    ),
    (
        "M02",
        "dense scores not rounded before sorting",
        "src/issuesense/retrieval/dense.py",
        "        rounded = np.round(scores, 6)\n",
        "        rounded = scores\n",
        "tests/test_dense_search.py::test_dense_search_rounds_scores_to_six_decimals_before_sort",
    ),
    (
        "M03",
        "node_ids shifted by one",
        "src/issuesense/retrieval/dense.py",
        "                    node_id=state.node_ids[int(row)],\n",
        "                    node_id=state.node_ids[int(row) - 1],\n",
        "tests/test_dense_search.py::test_dense_search_returns_the_node_id_of_the_same_issue",
    ),
    (
        "M04",
        "query cleaning replaced by strip",
        "src/issuesense/retrieval/dense.py",
        "        cleaned = clean(query)\n",
        "        cleaned = query.strip()\n",
        "tests/test_dense_search.py::test_dense_search_cleans_the_query_before_token_length_and_embedding",
    ),
    (
        "M05",
        "query_truncated always false",
        "src/issuesense/retrieval/dense.py",
        "            query_truncated=length > self.setting.budget,\n",
        "            query_truncated=False,\n",
        "tests/test_dense_search.py::test_dense_search_sets_query_truncated_from_the_model_token_count",
    ),
    (
        "M06",
        "building row status check not used",
        "src/issuesense/retrieval/dense.py",
        '            if row.status == "building":\n                if building_active:\n                    return self._status_readiness(repository, IndexStatus.LOADING)\n                # A stale record must not block forever.  Fall through to the\n                # full content check and old-index validation; the worker\n                # verifies digest coverage before any use.\n            elif row.status != "ready" or row.dimensions != index.config["dimensions"]:\n',
        '            if False:\n                pass\n            elif row.status != "ready" or row.dimensions != index.config["dimensions"]:\n',
        "tests/test_dense_build_state.py::test_build_running_in_another_process_is_loading",
    ),
    (
        "M07",
        "second content fingerprint after model load removed",
        "src/issuesense/retrieval/dense.py",
        '            runtime = self._runtime_or_load()\n            if self._current_content_fingerprint(repository) != content_fingerprint:\n                raise DenseIndexError("repository content changed while loading")\n            state = _ReadyState(\n',
        "            runtime = self._runtime_or_load()\n            state = _ReadyState(\n",
        "tests/test_dense_build_state.py::test_load_worker_checks_content_again_after_model_loading",
    ),
    (
        "M08",
        "product content-change check removed",
        "src/issuesense/embeddings/product.py",
        '    content_after = content_fingerprint_repository(engine, repository).fingerprint\n    if content_after != content_fingerprint or built.index_key != index_key:\n        raise DenseIndexError("repository content changed while the dense index was building")\n',
        "    content_after = content_fingerprint_repository(engine, repository).fingerprint\n",
        "tests/test_dense_build_state.py::test_product_build_refuses_content_changed_during_embedding",
    ),
    (
        "M09",
        "download size check removed",
        "src/issuesense/embeddings/download.py",
        '    if part.stat().st_size != item.size:\n        raise IssueSenseError(f"downloaded model file has the wrong size: {item.name}")\n',
        "    pass\n",
        "tests/test_embeddings_download.py::test_download_wrong_size_reports_size_not_only_hash",
    ),
]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    results = []
    for mid, description, rel, old, new, target in M:
        path = ROOT / rel
        original = path.read_text()
        count = original.count(old)
        if count != 1:
            raise SystemExit(f"{mid}: expected one match, found {count}")
        if not args.apply:
            print(mid, "count1", target)
            continue
        before = hashlib.sha256(original.encode()).hexdigest()
        path.write_text(original.replace(old, new, 1))
        _drop_pyc(path)
        started = time.perf_counter()
        try:
            completed = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", "-x", target],
                cwd=ROOT,
                text=True,
                capture_output=True,
                timeout=180,
            )
            output = (completed.stdout or "") + "\n" + (completed.stderr or "")
        finally:
            path.write_text(original)
            _drop_pyc(path)
        seconds = time.perf_counter() - started
        assert hashlib.sha256(path.read_text().encode()).hexdigest() == before
        caught = completed.returncode != 0
        results.append(
            {
                "id": mid,
                "description": description,
                "file": rel,
                "old": old,
                "new": new,
                "target": target,
                "returncode": completed.returncode,
                "caught": caught,
                "seconds": round(seconds, 2),
                "output_tail": "\n".join(output.splitlines()[-20:])[-1800:],
            }
        )
        print(mid, "CAUGHT" if caught else "MISSED", target.split("::")[-1], f"{seconds:.1f}s")
    if args.apply:
        Path("runs/r6a/mutation-manager-nine.json").write_text(json.dumps(results, indent=2) + "\n")
        print("applied", len(results), "caught", sum(bool(r["caught"]) for r in results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
