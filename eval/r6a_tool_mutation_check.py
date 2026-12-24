"""Own mutations for the new R6 dataset/evaluator/decider/guard tools."""

from __future__ import annotations

import contextlib

# ruff: noqa: E501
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
        "T01",
        "d<=0 boundary becomes strict d<0",
        "eval/r6_decide.py",
        "    if pooled_difference <= 0:\n",
        "    if pooled_difference < 0:\n",
        "tests/test_r6_decide.py::test_decision_line1_zero_or_negative",
    ),
    (
        "T02",
        "-0.03 boundary becomes inclusive",
        "eval/r6_decide.py",
        "    worse = sum(value < THRESHOLD for value in repository_differences.values())\n",
        "    worse = sum(value <= THRESHOLD for value in repository_differences.values())\n",
        "tests/test_r6_decide.py::test_decision_line2_positive_and_no_repository_below_three_points",
    ),
    (
        "T03",
        "one repository below triggers line3",
        "eval/r6_decide.py",
        "    if worse >= 2:\n",
        "    if worse >= 1:\n",
        "tests/test_r6_decide.py::test_decision_line4_exactly_one_repository_below_three_points",
    ),
    (
        "T04",
        "missing freeze-record existence check removed",
        "eval/r6_guard.py",
        "    if not path.is_file():\n",
        "    if False:\n",
        "tests/test_r6_decide.py::test_final_repositories_are_refused_without_a_freeze_record",
    ),
    (
        "T05",
        "protocol SHA check skipped",
        "eval/r6_guard.py",
        '    if record.get("protocol_sha256") != protocol_sha256():\n',
        "    if False:\n",
        "tests/test_r6_decide.py::test_guard_refuses_incomplete_or_wrong_record",
    ),
    (
        "T06",
        "approval contents not checked",
        "eval/r6_guard.py",
        '    if not isinstance(approval, dict) or not all(\n        isinstance(approval.get(key), str) and approval[key].strip()\n        for key in ("manager", "advisor", "date")\n    ):\n',
        "    if not isinstance(approval, dict):\n",
        "tests/test_r6_decide.py::test_guard_refuses_incomplete_or_wrong_record",
    ),
    (
        "T07",
        "dataset hash comparison skipped",
        "eval/r6_dataset.py",
        '    if fields[0] != actual:\n        raise R6DatasetError("the R6 dataset hash does not match its recorded freeze hash")\n',
        '    if False:\n        raise R6DatasetError("unused")\n',
        "tests/test_r6_dataset.py::test_dataset_hash_roundtrip_and_refusals",
    ),
    (
        "T08",
        "dataset repository filter removed from queries",
        "eval/r6_dataset.py",
        "        queries=tuple(query for query in dataset.queries if query.repository in keep),\n",
        "        queries=dataset.queries,\n",
        "tests/test_r6_dataset.py::test_select_single_repository_recomputes_scoped_counts",
    ),
    (
        "T09",
        "link accounting ignored",
        "eval/r6_dataset.py",
        "            links[key] += int(value)\n",
        "            links[key] += 0\n",
        "tests/test_r6_dataset.py::test_select_repositories_is_exactly_dev_v1",
    ),
    (
        "T10",
        "wins and losses swapped",
        "eval/r6_evaluate.py",
        "            if dense_hit and not bm25_hit:\n",
        "            if bm25_hit and not dense_hit:\n",
        "tests/test_r6_evaluate.py::test_wins_losses_are_defined_by_hit_at_5",
    ),
    (
        "T11",
        "length bin boundary <=512 becomes <512",
        "eval/r6_evaluate.py",
        '        "le_512": int(np.sum(array <= 512)),\n',
        '        "le_512": int(np.sum(array < 512)),\n',
        "tests/test_r6_evaluate.py::test_length_summary_bins_and_percentiles",
    ),
    (
        "T12",
        "dataset digest field replaced by empty-bytes digest",
        "eval/r6_dataset.py",
        "    digest = hashlib.sha256(payload).hexdigest()\n",
        '    digest = hashlib.sha256(b"").hexdigest()\n',
        "tests/test_r6_dataset.py::test_dataset_hash_roundtrip_and_refusals",
    ),
    (
        "T13",
        "evaluation prints before the data/hash check",
        "eval/r6_evaluate.py",
        "    dataset = load_frozen_dataset(args.dataset, hash_record=args.dataset_hash_record)\n",
        '    print("RESULT LEAK")\n    dataset = load_frozen_dataset(args.dataset, hash_record=args.dataset_hash_record)\n',
        "tests/test_r6_evaluate.py::test_missing_dataset_hash_refuses_and_writes_nothing",
    ),
]


def main() -> int:
    results = []
    for mid, description, rel, old, new, target in M:
        path = ROOT / rel
        original = path.read_text()
        count = original.count(old)
        if count != 1:
            raise SystemExit(f"{mid}: expected one match, found {count}")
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
                "seconds": round(time.perf_counter() - started, 2),
                "output_tail": "\n".join(output.splitlines()[-20:])[-1800:],
            }
        )
        print(mid, "CAUGHT" if caught else "MISSED", target.split("::")[-1])
    Path("runs/r6a/mutation-tools.json").write_text(json.dumps(results, indent=2) + "\n")
    print("applied", len(results), "caught", sum(bool(r["caught"]) for r in results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
