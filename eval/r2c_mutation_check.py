"""R2c mutation evidence: break one new rule at a time, observe a test, restore."""
# ruff: noqa: E501

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
M = [
    (
        "M01",
        "content freshness falls back to old last_seen fingerprint",
        "src/issuesense/retrieval/dense.py",
        "    def _current_content_fingerprint(self, repository: str) -> str:\n        return content_fingerprint_repository(self.engine, repository).fingerprint\n",
        "    def _current_content_fingerprint(self, repository: str) -> str:\n        from issuesense.evaluation.fingerprint import fingerprint_repository\n\n        return fingerprint_repository(self.engine, repository).fingerprint\n",
        "tests/test_dense_readiness.py::test_dense_ready_state_ignores_last_seen_but_not_title_change",
    ),
    (
        "M02",
        "auto device ignores missing GPU",
        "src/issuesense/embeddings/runtime.py",
        '    if choice is None or choice.lower() == "auto":\n        return "mps" if _mps_available() else "cpu"\n',
        '    if choice is None or choice.lower() == "auto":\n        return "mps"\n',
        "tests/test_dense_readiness.py::test_device_auto_without_gpu_and_forced_cpu",
    ),
    (
        "M03",
        "forced-CPU environment setting ignored",
        "src/issuesense/embeddings/runtime.py",
        '    if choice is None:\n        choice = os.environ.get("ISSUESENSE_DENSE_DEVICE", "").strip() or None\n',
        "    if choice is None:\n        choice = None\n",
        "tests/test_dense_readiness.py::test_device_auto_without_gpu_and_forced_cpu",
    ),
    (
        "M04",
        "ready state never invalidated",
        "src/issuesense/retrieval/dense.py",
        "            if (\n                current_content == state.content_fingerprint\n                and self._signature(repository) == state.signature\n            ):\n                return self._ready_readiness(repository, state)\n",
        "            if True:\n                return self._ready_readiness(repository, state)\n",
        "tests/test_dense_readiness.py::test_dense_ready_state_ignores_last_seen_but_not_title_change",
    ),
    (
        "M05",
        "index stat signature not checked",
        "src/issuesense/retrieval/dense.py",
        "                and self._signature(repository) == state.signature\n",
        "                and True\n",
        "tests/test_dense_readiness.py::test_dense_readiness_notices_changed_index_without_restart",
    ),
    (
        "M06",
        "background loading thread not started",
        "src/issuesense/retrieval/dense.py",
        "        thread.start()\n",
        "        pass  # mutation: loading never starts\n",
        "tests/test_dense_readiness.py::test_dense_readiness_is_loading_in_background_then_ready",
    ),
    (
        "M07",
        "dense score rounding to six decimals removed",
        "src/issuesense/evaluation/r2b.py",
        "                            rounded = np.round(scores, 6)\n",
        "                            rounded = scores\n",
        "tests/test_dense_evaluation.py::test_dense_rounds_scores_to_six_decimals_before_ranking",
    ),
    (
        "M08",
        "missing required dense vector skipped",
        "src/issuesense/evaluation/r2b.py",
        '                            if row is None:\n                                raise KeyError("required dense text has no stored vector")\n',
        "                            if row is None:\n                                continue\n",
        "tests/test_dense_evaluation.py::test_dense_refuses_a_required_text_without_a_vector",
    ),
    (
        "M09",
        "RRF 12-decimal equal-sum rounding removed",
        "src/issuesense/retrieval/hybrid.py",
        "    return sorted(scores, key=lambda number: (-round(scores[number], 12), number))\n",
        "    return sorted(scores, key=lambda number: (-scores[number], number))\n",
        "tests/test_dense_index.py::test_rrf_equal_sums_are_a_tie_after_12_decimal_rounding",
    ),
    (
        "M10",
        "RRF ranks start at zero",
        "src/issuesense/retrieval/hybrid.py",
        "    for rank, number in enumerate(bm25_numbers[:depth], start=1):\n        scores[int(number)] = scores.get(int(number), 0.0) + 1.0 / (k + rank)\n    for rank, number in enumerate(dense_numbers[:depth], start=1):\n",
        "    for rank, number in enumerate(bm25_numbers[:depth], start=0):\n        scores[int(number)] = scores.get(int(number), 0.0) + 1.0 / (k + rank)\n    for rank, number in enumerate(dense_numbers[:depth], start=0):\n",
        "tests/test_dense_index.py::test_rrf_ranks_are_one_based",
    ),
    (
        "M11",
        "incremental build no longer reuses old vectors",
        "src/issuesense/embeddings/product.py",
        "        precomputed=previous,\n",
        "        precomputed=None,\n",
        "tests/test_embeddings_product.py::test_product_build_is_incremental_and_drops_changed_or_deleted_vectors",
    ),
    (
        "M12",
        "product build refuses changed text set",
        "src/issuesense/embeddings/product.py",
        "        allow_changed_texts=True,\n",
        "        allow_changed_texts=False,\n",
        "tests/test_embeddings_product.py::test_product_build_is_incremental_and_drops_changed_or_deleted_vectors",
    ),
    (
        "M13",
        "product build leaves old issue_embedding rows",
        "src/issuesense/embeddings/product.py",
        "            session.execute(\n                delete(IssueEmbedding).where(IssueEmbedding.embedding_index_id == index_row.id)\n            )\n",
        "            pass\n",
        "tests/test_embeddings_product.py::test_product_build_is_incremental_and_drops_changed_or_deleted_vectors",
    ),
    (
        "M14",
        "product resume ignores completed parts",
        "src/issuesense/embeddings/index.py",
        '    for path in sorted((directory / PARTS_DIR).glob("part-*.npz")):\n',
        "    for path in []:\n",
        "tests/test_embeddings_product.py::test_product_build_resumes_after_interruption",
    ),
    (
        "M15",
        "product BuildResult counts unique texts as issues",
        "src/issuesense/embeddings/product.py",
        "        issue_count=len(current),\n        unique_texts=len(texts),\n",
        "        issue_count=len(texts),\n        unique_texts=len(texts),\n",
        "tests/test_embeddings_product.py::test_product_build_counts_issues_not_unique_texts",
    ),
    (
        "M16",
        "downloader does not create nested file parent",
        "src/issuesense/embeddings/download.py",
        "    destination.parent.mkdir(parents=True, exist_ok=True)\n",
        "    pass\n",
        "tests/test_embeddings_download.py::test_download_can_resume_partial_with_range_and_verifies",
    ),
    (
        "M17",
        "download ignores resume Range header",
        "src/issuesense/embeddings/download.py",
        '    headers = {"Range": f"bytes={offset}-"} if offset else {}\n',
        "    headers = {}\n",
        "tests/test_embeddings_download.py::test_download_can_resume_partial_with_range_and_verifies",
    ),
    (
        "M18",
        "download accepts a wrong SHA-256",
        "src/issuesense/embeddings/download.py",
        '    if _hash_file(part) != item.sha256:\n        part.unlink()\n        raise IssueSenseError(f"downloaded model file SHA-256 mismatch: {item.name}")\n',
        '    if False:\n        part.unlink()\n        raise IssueSenseError(f"downloaded model file SHA-256 mismatch: {item.name}")\n',
        "tests/test_embeddings_download.py::test_download_refuses_wrong_hash",
    ),
    (
        "M19",
        "download skips confirmation",
        "src/issuesense/embeddings/download.py",
        "    if not yes and not existing_ok:\n",
        "    if False:\n",
        "tests/test_embeddings_download.py::test_download_confirmation_can_cancel_before_network",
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
        before = hashlib.sha256(original.encode()).hexdigest()
        if original.count(old) != 1:
            print(mid, "NOT APPLIED count", original.count(old))
            results.append({"id": mid, "applied": False, "count": original.count(old)})
            if args.apply:
                continue
            continue
        if not args.apply:
            print(mid, "count1", target)
            continue
        path.write_text(original.replace(old, new, 1))
        try:
            started = time.perf_counter()
            completed = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", "-x", target],
                cwd=ROOT,
                text=True,
                capture_output=True,
                timeout=180,
            )
            seconds = time.perf_counter() - started
            output = (completed.stdout or "") + "\n" + (completed.stderr or "")
        finally:
            path.write_text(original)
        after = hashlib.sha256(path.read_text().encode()).hexdigest()
        assert before == after, f"restore failed {mid}"
        summary = [
            line.strip() for line in output.splitlines() if " failed" in line or " passed" in line
        ]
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
                "summary": summary[-2:],
                "output_tail": "\n".join(output.splitlines()[-25:])[-2000:],
            }
        )
        print(mid, "CAUGHT" if caught else "MISSED", target.split("::")[-1], f"{seconds:.1f}s")
    if args.apply:
        Path("runs/r2c/mutation-log.json").write_text(json.dumps(results, indent=2) + "\n")
        print(
            "applied",
            len([r for r in results if r.get("applied", True)]),
            "caught",
            sum(r.get("caught", False) for r in results),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
