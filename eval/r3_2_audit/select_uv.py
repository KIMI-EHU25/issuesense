"""Draw the R3.2 uv confirmation-audit selection (seed 20261227)."""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEED = 20261227
QUOTAS = {
    "closed_by_merged_pr": 50,
    "related_merged_pr": 40,
    "duplicate": 15,
    "reopened": 15,
}


def main() -> None:
    excluded = set(json.loads((HERE / "excluded_issues_before_r3_2.json").read_text()))
    claims = [
        json.loads(line)
        for line in (HERE / "all_claims_uv.jsonl").read_text().splitlines()
        if line.strip()
    ]
    eligible = [claim for claim in claims if int(claim["issue"]) not in excluded]
    print("eligible", len(eligible), "by category", dict(Counter(c["category"] for c in eligible)))
    rng = random.Random(SEED)
    selected: list[dict[str, object]] = []
    for category, quota in QUOTAS.items():
        candidates = [claim for claim in eligible if claim["category"] == category]
        picked = rng.sample(candidates, min(quota, len(candidates)))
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
