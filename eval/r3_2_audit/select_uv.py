"""Draw the final R3.2 uv confirmation-audit selection (seed 20261229)."""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEED = 20261229
QUOTAS = {
    "closed_by_merged_pr": 30,
    "related_merged_pr": 30,
    "duplicate": 30,
    "reopened": 30,
}


def main() -> None:
    excluded = set(json.loads((HERE / "excluded_issues_before_final.json").read_text()))
    claims = [
        json.loads(line)
        for line in (HERE / "all_claims_uv.jsonl").read_text().splitlines()
        if line.strip()
    ]
    eligible = [claim for claim in claims if int(claim["issue"]) not in excluded]
    print("eligible", len(eligible), "by category", dict(Counter(c["category"] for c in eligible)))
    rng = random.Random(SEED)
    selected: list[dict[str, object]] = []
    used_issues: set[int] = set()
    for category, quota in QUOTAS.items():
        candidates = sorted(
            (claim for claim in eligible if claim["category"] == category),
            key=lambda claim: (int(claim["issue"]), str(claim["source_url"])),
        )
        rng.shuffle(candidates)
        picked: list[dict[str, object]] = []
        for claim in candidates:
            if int(claim["issue"]) in used_issues:
                continue
            picked.append(claim)
            used_issues.add(int(claim["issue"]))
            if len(picked) == quota:
                break
        selected.extend(picked)
        print(category, "pool", len(candidates), "selected", len(picked))
    selected.sort(
        key=lambda claim: (
            str(claim["category"]),
            int(claim["issue"]),
            str(claim["source_url"]),
        )
    )
    (HERE / "selection_final_uv.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in selected)
    )
    (HERE / "selection_final_uv.meta.json").write_text(
        json.dumps(
            {
                "seed": SEED,
                "quotas": QUOTAS,
                "selected": dict(Counter(str(row["category"]) for row in selected)),
                "excluded_issues": len(excluded),
                "distinct_issues": len({int(row["issue"]) for row in selected}),
                "verdicts": None,
            },
            indent=1,
            sort_keys=True,
        )
        + "\n"
    )
    print("selected", len(selected), Counter(str(row["category"]) for row in selected))


if __name__ == "__main__":
    main()
