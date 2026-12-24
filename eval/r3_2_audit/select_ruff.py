"""Draw the R3.2 ruff confirmation-audit selection (seed 20261228)."""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEED = 20261228
QUOTAS = {
    "closed_by_merged_pr": 60,
    "related_merged_pr": 25,
    "duplicate": 10,
    "reopened": 5,
}


def main() -> None:
    claims = [
        json.loads(line)
        for line in (HERE / "all_claims_ruff.jsonl").read_text().splitlines()
        if line.strip()
    ]
    rng = random.Random(SEED)
    selected: list[dict[str, object]] = []
    for category, quota in QUOTAS.items():
        candidates = [claim for claim in claims if claim["category"] == category]
        selected.extend(rng.sample(candidates, min(quota, len(candidates))))
        print(category, "pool", len(candidates), "selected", min(quota, len(candidates)))
    selected.sort(
        key=lambda claim: (
            str(claim["category"]),
            int(claim["issue"]),
            str(claim["source_url"]),
        )
    )
    (HERE / "selection_final_ruff.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in selected)
    )
    (HERE / "selection_final_ruff.meta.json").write_text(
        json.dumps(
            {
                "seed": SEED,
                "quotas": QUOTAS,
                "selected": dict(Counter(str(row["category"]) for row in selected)),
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
