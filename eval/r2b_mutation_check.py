"""R2b mutation evidence: break one rule at a time, observe a test, restore."""
# ruff: noqa: E501

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _text_target(name: str) -> str:
    return f"tests/test_embeddings_texts.py::{name}"


def _index_target(name: str) -> str:
    return f"tests/test_dense_index.py::{name}"


def _eval_target(name: str) -> str:
    return f"tests/test_dense_evaluation.py::{name}"


RETRIEVERS = "tests/test_retrievers.py"
GOLDEN = "test_clean_document_and_query_text_golden_values"
STRICT = "test_document_text_at_is_strict_before_and_state_at_inclusive_is_at_time"
SNAPSHOT_ONLY = "test_snapshot_only_current_text_is_added_even_without_a_historical_state"
MANIFEST = "test_manifest_and_vector_mismatch_are_refused"
MISSING_VECTOR = "test_missing_vector_and_wrong_model_file_hash"
RESUME = "test_build_resume_restore_and_repeated_identical"
RRF = "test_rrf_by_hand_depth_union_and_ties"
D8 = "test_d8_choices_use_only_other_labels_and_wrong_mix_differs"
CANDIDATE = "test_dense_candidate_time_state_uses_strict_replay_and_current_snapshot"
RANKING = "test_dense_ranking_direction_ties_multiple_answers_and_direct_rank"

MUTATIONS = [
    (
        "M01",
        "omit snapshot-only current document texts",
        "src/issuesense/embeddings/texts.py",
        "            current = snapshot_document_text(issue)\n            if current:\n                texts.add(current)\n",
        "            current = snapshot_document_text(issue)\n            if False:\n                texts.add(current)\n",
        _text_target(SNAPSHOT_ONLY),
    ),
    (
        "M02",
        "separate title/body with space instead of newline",
        "src/issuesense/embeddings/texts.py",
        '    return (clean(title) + "\\n" + clean(body)).strip()\n',
        '    return (clean(title) + " " + clean(body)).strip()\n',
        _text_target(GOLDEN),
    ),
    (
        "M03",
        "do not trim cleaned text",
        "src/issuesense/embeddings/texts.py",
        '    return tokenizer("A").clean(text or "").strip()\n',
        '    return tokenizer("A").clean(text or "")\n',
        _text_target(GOLDEN),
    ),
    (
        "M04",
        "use current body for creation title_body query",
        "src/issuesense/embeddings/texts.py",
        'clean(state_text(issue.creation_state("body")))',
        "clean(issue.current_body)",
        _text_target(GOLDEN),
    ),
    (
        "M05",
        "document_text_at uses current title",
        "src/issuesense/embeddings/texts.py",
        '        issue.text_before("title", moment),\n',
        "        issue.current_title,\n",
        _text_target(STRICT),
    ),
    (
        "M06",
        "inclusive state lookup drops equal-time state",
        "src/issuesense/embeddings/texts.py",
        "        applicable = [state for state in versions if state.valid_from <= moment]\n",
        "        applicable = [state for state in versions if state.valid_from < moment]\n",
        _text_target(STRICT),
    ),
    (
        "M07",
        "a text gap is returned as text",
        "src/issuesense/embeddings/texts.py",
        "    if state is None or state.is_gap or state.text is None:\n",
        "    if state is None or state.text is None:\n",
        _text_target(GOLDEN),
    ),
    (
        "M08",
        "manifest vector SHA is not checked",
        "src/issuesense/embeddings/index.py",
        '    if _sha256_file(vectors_path) != manifest.get("vector_sha256"):\n',
        "    if False:\n",
        _index_target(MANIFEST),
    ),
    (
        "M09",
        "manifest dimension mismatch not refused",
        "src/issuesense/embeddings/index.py",
        '    if manifest.get("dimensions") != config["dimensions"]:\n',
        "    if False:\n",
        _index_target(MANIFEST),
    ),
    (
        "M10",
        "require_vector silently returns first vector",
        "src/issuesense/embeddings/index.py",
        '        if row is None:\n            raise DenseIndexError("a required text has no dense vector")\n',
        "        if row is None:\n            return cast(np.ndarray, self.vectors[0])\n",
        _index_target(MISSING_VECTOR),
    ),
    (
        "M11",
        "resume ignores completed part files",
        "src/issuesense/embeddings/index.py",
        '    for path in sorted((directory / PARTS_DIR).glob("part-*.npz")):\n',
        "    for path in []:\n",
        _index_target(RESUME),
    ),
    (
        "M12",
        "candidate set uses inclusive creation time",
        "src/issuesense/evaluation/r2b.py",
        "            mask = np.asarray([created_at < quote.created_at for created_at in created], dtype=bool)\n",
        "            mask = np.asarray([created_at <= quote.created_at for created_at in created], dtype=bool)\n",
        _eval_target(CANDIDATE),
    ),
    (
        "M13",
        "replay digest takes state at query time",
        "src/issuesense/evaluation/r2b.py",
        "    row = bisect_left(moments, moment) - 1\n",
        "    row = bisect_right(moments, moment) - 1\n",
        _eval_target(CANDIDATE),
    ),
    (
        "M14",
        "dense similarity direction reversed",
        "src/issuesense/evaluation/r2b.py",
        "    order = np.lexsort((numbers, -rounded))\n",
        "    order = np.lexsort((numbers, rounded))\n",
        _eval_target(RANKING),
    ),
    (
        "M15",
        "equal dense score tie favors higher issue number",
        "src/issuesense/evaluation/r2b.py",
        "    order = np.lexsort((numbers, -rounded))\n",
        "    order = np.lexsort((-numbers, -rounded))\n",
        _eval_target(RANKING),
    ),
    (
        "M16",
        "hybrid ignores depth on dense list",
        "src/issuesense/evaluation/r2b.py",
        "    for rank, number in enumerate(dense_numbers[:depth], start=1):\n",
        "    for rank, number in enumerate(dense_numbers, start=1):\n",
        _index_target(RRF),
    ),
    (
        "M17",
        "hybrid ignores depth on BM25 list",
        "src/issuesense/evaluation/r2b.py",
        "    for rank, number in enumerate(bm25_numbers[:depth], start=1):\n",
        "    for rank, number in enumerate(bm25_numbers, start=1):\n",
        _index_target(RRF),
    ),
    (
        "M18",
        "cross selection uses the same repository labels",
        "src/issuesense/evaluation/r2b.py",
        "            metrics_by_repository[next(other for other in repositories if other != repository)]\n",
        "            metrics_by_repository[repository]\n",
        _index_target(D8),
    ),
    (
        "M19",
        "hybrid reports READY when a component is unavailable",
        "src/issuesense/retrieval/hybrid.py",
        "                    status=ready.status,\n                    index_id=ready.index_id,\n",
        "                    status=IndexStatus.READY,\n                    index_id=ready.index_id,\n",
        "tests/test_retrievers.py::test_hybrid_readiness_propagates_component_and_ready_shape",
    ),
    (
        "M20",
        "missing model reported as missing index",
        "src/issuesense/retrieval/dense.py",
        "            return status(IndexStatus.MODEL_MISSING)\n",
        "            return status(IndexStatus.MISSING)\n",
        "tests/test_retrievers.py::test_dense_readiness_model_missing_missing_loading_incompatible",
    ),
    (
        "M21",
        "BUILDING marker ignored",
        "src/issuesense/retrieval/dense.py",
        '        if (directory / BUILDING_NAME).exists() and not (directory / "manifest.json").is_file():\n',
        "        if False:\n",
        "tests/test_retrievers.py::test_dense_readiness_model_missing_missing_loading_incompatible",
    ),
    (
        "M22",
        "invalid manifest reported as missing instead of incompatible",
        "src/issuesense/retrieval/dense.py",
        "        except DenseIndexError:\n            return status(IndexStatus.INCOMPATIBLE)\n",
        "        except DenseIndexError:\n            return status(IndexStatus.MISSING)\n",
        "tests/test_retrievers.py::test_dense_readiness_model_missing_missing_loading_incompatible",
    ),
    (
        "M23",
        "RRF tie favors higher issue number",
        "src/issuesense/evaluation/r2b.py",
        "    return sorted(scores, key=lambda number: (-scores[number], number))\n",
        "    return sorted(scores, key=lambda number: (-scores[number], -number))\n",
        _index_target(RRF),
    ),
]


def main() -> int:
    apply = "--apply" in sys.argv
    results = []
    for mutation_id, description, rel, old, new, target in MUTATIONS:
        path = ROOT / rel
        original = path.read_text()
        before = hashlib.sha256(original.encode("utf-8")).hexdigest()
        if original.count(old) != 1:
            results.append(
                {
                    "id": mutation_id,
                    "description": description,
                    "applied": False,
                    "old_count": original.count(old),
                }
            )
            print(mutation_id, "NOT APPLIED count", original.count(old))
            continue
        if not apply:
            print(mutation_id, "count1", target)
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
        after = hashlib.sha256(path.read_text().encode("utf-8")).hexdigest()
        assert before == after, f"restore failed for {mutation_id}"
        failed = [
            line.strip() for line in output.splitlines() if line.strip().startswith("FAILED ")
        ]
        summary = [
            line.strip() for line in output.splitlines() if " failed" in line or " passed" in line
        ]
        results.append(
            {
                "id": mutation_id,
                "description": description,
                "applied": True,
                "file": rel,
                "old": old,
                "new": new,
                "target": target,
                "returncode": completed.returncode,
                "caught": completed.returncode != 0,
                "seconds": round(seconds, 2),
                "failed": failed[:2],
                "summary": summary[-2:],
                "output_tail": "\n".join(output.splitlines()[-30:])[-2500:],
            }
        )
        print(
            mutation_id,
            "CAUGHT" if completed.returncode != 0 else "MISSED",
            target.split("::")[-1],
            f"{seconds:.1f}s",
        )
    if apply:
        Path("runs/r2b/mutation-log.json").write_text(json.dumps(results, indent=2) + "\n")
        print(
            "applied",
            len([item for item in results if item.get("applied")]),
            "caught",
            sum(item.get("caught", False) for item in results),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
