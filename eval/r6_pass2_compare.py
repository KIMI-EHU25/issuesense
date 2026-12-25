"""Compare the accepted R2b rehearsal output with the R6 new-history pass."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


def _rows(path: Path) -> dict[tuple[str, str, str, str, int], dict[str, Any]]:
    rows = (json.loads(line) for line in path.read_text().splitlines())
    return {
        (row["system"], row["mode"], row["query_form"], row["repository"], row["issue_number"]): row
        for row in rows
    }


def _diff(a: Any, b: Any, path: str = "") -> list[tuple[str, Any, Any]]:
    if isinstance(a, dict) and isinstance(b, dict):
        out: list[tuple[str, Any, Any]] = []
        for key in sorted(set(a) | set(b)):
            if key not in a or key not in b:
                out.append((path + "/" + key, a.get(key), b.get(key)))
            else:
                out.extend(_diff(a[key], b[key], path + "/" + key))
        return out
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        out = []
        for index, (left, right) in enumerate(zip(a, b, strict=True)):
            out.extend(_diff(left, right, f"{path}/{index}"))
        return out
    return [] if a == b else [(path, a, b)]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pass1-results", type=Path, default=Path("runs/r6-rehearsal/results.json")
    )
    parser.add_argument(
        "--pass1-rows", type=Path, default=Path("runs/r6-rehearsal/per-query.jsonl")
    )
    parser.add_argument(
        "--pass2-results", type=Path, default=Path("runs/r6-pass2/freeze-run/results.json")
    )
    parser.add_argument(
        "--pass2-rows", type=Path, default=Path("runs/r6-pass2/freeze-run/per-query.jsonl")
    )
    parser.add_argument("--output", type=Path, default=Path("runs/r6-pass2/compare.json"))
    args = parser.parse_args(argv)
    old, new = _rows(args.pass1_rows), _rows(args.pass2_rows)
    changed: list[dict[str, Any]] = []
    hits: list[dict[str, Any]] = []
    for key in sorted(old):
        before, after = old[key], new[key]
        for field in ("first_correct_rank", "direct_target_rank", "top10"):
            if before[field] != after[field]:
                changed.append(
                    {
                        "repository": key[3],
                        "query_issue": key[4],
                        "system": key[0],
                        "mode": key[1],
                        "query_form": key[2],
                        "field": field,
                        "old": before[field],
                        "new": after[field],
                    }
                )
        for k in (1, 3, 5, 10):
            a = bool(before["first_correct_rank"] and before["first_correct_rank"] <= k)
            b = bool(after["first_correct_rank"] and after["first_correct_rank"] <= k)
            if a != b:
                hits.append(
                    {
                        "repository": key[3],
                        "query_issue": key[4],
                        "system": key[0],
                        "mode": key[1],
                        "query_form": key[2],
                        "hit": k,
                        "old": a,
                        "new": b,
                    }
                )
    oldr = json.loads(args.pass1_results.read_text())
    newr = json.loads(args.pass2_results.read_text())
    metric_changes = [
        {"path": p, "old": a, "new": b} for p, a, b in _diff(oldr["metrics"], newr["metrics"])
    ]
    non_interval = [row for row in metric_changes if "/interval/" not in row["path"]]
    summary = {
        "rows_compared": len(old),
        "changed_rows": changed,
        "changed_row_fields": [
            {
                "system": key[0],
                "mode": key[1],
                "query_form": key[2],
                "field": key[3],
                "count": count,
            }
            for key, count in sorted(
                Counter(
                    (row["system"], row["mode"], row["query_form"], row["field"]) for row in changed
                ).items()
            )
        ],
        "hit_changes": hits,
        "non_r0_hit_changes": [row for row in hits if row["system"] != "r0"],
        "changed_totals": non_interval,
        "changed_interval_leaves": len(metric_changes) - len(non_interval),
        "all_snapshot_totals_equal": all(
            not row["path"].startswith(
                ("/bm25_60/snapshot", "/dense_1/snapshot", "/hybrid_13/snapshot")
            )
            or row["path"].endswith("/interval")
            for row in non_interval
        ),
        "changed_row_count": len(changed),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(
        "rows",
        len(old),
        "changed rows",
        len(changed),
        "hit changes",
        len(hits),
        "changed totals",
        len(non_interval),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
