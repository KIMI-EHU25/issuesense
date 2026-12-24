"""Apply the pre-written R6 decision rule and print the single applicable line."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from r6_guard import guard_repositories

THRESHOLD = -0.03
REPOSITORY_COUNT = 3


@dataclass(frozen=True)
class Decision:
    line: int
    default: str
    text: str

    def as_dict(self) -> dict[str, object]:
        return {"line": self.line, "default": self.default, "text": self.text}


def decide(pooled_difference: float, repository_differences: Mapping[str, float]) -> Decision:
    """Return exactly one of the four pre-written R6 lines (no rounding)."""

    if len(repository_differences) != REPOSITORY_COUNT:
        raise ValueError("R6 decision needs exactly three repository differences")
    if pooled_difference <= 0:
        return Decision(
            1,
            "bm25",
            "LINE 1 — d <= 0: BM25 becomes the default.",
        )
    worse = sum(value < THRESHOLD for value in repository_differences.values())
    if worse == 0:
        return Decision(
            2,
            "dense",
            "LINE 2 — d > 0 and no repository has d_r < -0.03: dense stays the default.",
        )
    if worse >= 2:
        return Decision(
            3,
            "bm25",
            f"LINE 3 — d > 0 and {worse} repositories have d_r < -0.03: BM25 becomes the default.",
        )
    return Decision(
        4,
        "advisor",
        "LINE 4 — d > 0 and exactly one repository has d_r < -0.03: "
        "the Advisor and the Product Owner decide.",
    )


def decide_from_results(results: Mapping[str, object]) -> Decision:
    primary = results["primary"]
    if not isinstance(primary, dict):
        raise ValueError("results.primary is missing")
    difference = primary["difference"]
    if not isinstance(difference, dict):
        raise ValueError("primary.difference is missing")
    pooled = difference["pooled"]
    per_repository = difference["per_repository"]
    if not isinstance(pooled, dict) or not isinstance(per_repository, dict):
        raise ValueError("primary.difference is incomplete")
    return decide(
        float(pooled["point"]),
        {str(repo): float(value["point"]) for repo, value in per_repository.items()},
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, nargs="?", default=Path("runs/r6/results.json"))
    parser.add_argument("--freeze-record", type=Path)
    args = parser.parse_args(argv)
    results = json.loads(args.results.read_text())
    repositories = results.get("repositories", [])
    guard_repositories(repositories, args.freeze_record)
    decision = decide_from_results(results)
    print(decision.text)
    print(json.dumps(decision.as_dict(), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
