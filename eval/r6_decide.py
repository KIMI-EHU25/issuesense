"""Apply the pre-written R6 decision rule from whole-number Hit@5 counts."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from r6_db import require_r6_database
from r6_freeze import guard_for_scoring
from r6_guard import FINAL_REPOSITORIES

from issuesense.evaluation.dataset import EvaluationDataset, load_dataset

REPOSITORY_COUNT = 3


@dataclass(frozen=True)
class HitTally:
    """Hit@5 counts with their eligible-query denominator."""

    dense_hits: int | float | None
    bm25_hits: int | float | None
    queries: int | float | None


@dataclass(frozen=True)
class Decision:
    line: int | None
    default: str | None
    text: str

    def as_dict(self) -> dict[str, object]:
        return {"line": self.line, "default": self.default, "text": self.text}


def _no_decision(reason: str) -> Decision:
    return Decision(None, None, f"NO DECISION — {reason}")


def _tally_problem(tally: HitTally, label: str) -> str | None:
    values = (tally.dense_hits, tally.bm25_hits, tally.queries)
    for name, value in zip(("dense_hits", "bm25_hits", "queries"), values, strict=True):
        if value is None:
            return f"{label}: primary estimate is missing ({name})"
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return f"{label}: primary estimate is undefined ({name})"
        if not math.isfinite(float(value)):
            return f"{label}: primary estimate is undefined (non-finite {name})"
        if float(value) != int(value):
            return f"{label}: {name} is not a whole number"
    dense_hits, bm25_hits, queries = (int(value) for value in values if value is not None)
    if queries <= 0:
        return f"{label}: no eligible primary queries"
    if dense_hits < 0 or bm25_hits < 0 or dense_hits > queries or bm25_hits > queries:
        return f"{label}: hit count is outside its eligible query denominator"
    return None


def decide(pooled: HitTally | None, repositories: Mapping[str, HitTally | None]) -> Decision:
    """Return exactly one of four lines, or no decision with a stated reason."""

    if pooled is None:
        return _no_decision("primary pooled estimate is missing")
    if len(repositories) != REPOSITORY_COUNT:
        return _no_decision(
            f"exactly three repository tallies are required; got {len(repositories)}"
        )
    problem = _tally_problem(pooled, "pooled")
    if problem is not None:
        return _no_decision(problem)
    for repository, tally in repositories.items():
        if tally is None:
            return _no_decision(f"{repository}: primary estimate is missing")
        problem = _tally_problem(tally, repository)
        if problem is not None:
            return _no_decision(problem)

    assert pooled.dense_hits is not None and pooled.bm25_hits is not None
    assert pooled.queries is not None
    dense_sum = 0
    bm25_sum = 0
    query_sum = 0
    for tally in repositories.values():
        assert tally is not None
        assert tally.dense_hits is not None and tally.bm25_hits is not None
        assert tally.queries is not None
        dense_sum += int(tally.dense_hits)
        bm25_sum += int(tally.bm25_hits)
        query_sum += int(tally.queries)
    if dense_sum != int(pooled.dense_hits):
        return _no_decision("repository dense hits do not add up to the pooled hits")
    if bm25_sum != int(pooled.bm25_hits):
        return _no_decision("repository BM25 hits do not add up to the pooled hits")
    if query_sum != int(pooled.queries):
        return _no_decision("repository queries do not add up to the pooled queries")
    dense = int(pooled.dense_hits)
    bm25 = int(pooled.bm25_hits)
    if dense <= bm25:
        return Decision(1, "bm25", "LINE 1 — d <= 0: BM25 becomes the default.")

    worse: list[str] = []
    for repository, tally in repositories.items():
        assert tally is not None
        assert tally.dense_hits is not None and tally.bm25_hits is not None
        assert tally.queries is not None
        # Whole-number form: share differences are not rounded first.
        if 100 * (int(tally.dense_hits) - int(tally.bm25_hits)) < -3 * int(tally.queries):
            worse.append(repository)
    if not worse:
        return Decision(
            2,
            "dense",
            "LINE 2 — d > 0 and no repository has d_r < -0.03: dense stays the default.",
        )
    if len(worse) >= 2:
        return Decision(
            3,
            "bm25",
            f"LINE 3 — d > 0 and {len(worse)} repositories have d_r < -0.03: "
            "BM25 becomes the default.",
        )
    return Decision(
        4,
        "advisor",
        "LINE 4 — d > 0 and exactly one repository has d_r < -0.03: "
        "the Advisor and the Product Owner decide.",
    )


def _tally_from_block(counts: Mapping[str, Any], key: str) -> HitTally | None:
    dense = counts.get("dense", {})
    bm25 = counts.get("bm25", {})
    queries = counts.get("queries", {})
    if not all(isinstance(item, Mapping) for item in (dense, bm25, queries)):
        return None
    return HitTally(
        dense.get(key),
        bm25.get(key),
        queries.get(key),
    )


def decide_from_results(results: Mapping[str, object]) -> Decision:
    primary = results.get("primary")
    if not isinstance(primary, Mapping):
        return _no_decision("primary comparison is missing")
    difference = primary.get("difference")
    if not isinstance(difference, Mapping):
        return _no_decision("primary difference is missing")
    for scope in ("pooled",):
        block = difference.get(scope)
        if not isinstance(block, Mapping) or not isinstance(block.get("point"), (int, float)):
            return _no_decision("primary difference point is undefined")
        if not math.isfinite(float(block["point"])):
            return _no_decision("primary difference point is undefined (non-finite)")
    per_repo_difference = difference.get("per_repository")
    if not isinstance(per_repo_difference, Mapping) or len(per_repo_difference) != REPOSITORY_COUNT:
        return _no_decision("primary per-repository difference is undefined")
    named_value = results.get("repositories")
    if not isinstance(named_value, list) or sorted(str(x) for x in named_value) != sorted(
        str(x) for x in per_repo_difference
    ):
        return _no_decision("result repositories do not match the per-repository tallies")
    for repo, block in per_repo_difference.items():
        if not isinstance(block, Mapping) or not isinstance(block.get("point"), (int, float)):
            return _no_decision(f"{repo}: primary difference point is undefined")
        if not math.isfinite(float(block["point"])):
            return _no_decision(f"{repo}: primary difference point is undefined (non-finite)")
    counts = primary.get("hit_counts")
    if not isinstance(counts, Mapping):
        return _no_decision("primary whole-number hit counts are missing")
    dense = counts.get("dense", {}).get("per_repository", {})
    bm25 = counts.get("bm25", {}).get("per_repository", {})
    queries = counts.get("queries", {}).get("per_repository", {})
    pooled_dense = counts.get("dense", {}).get("pooled")
    pooled_bm25 = counts.get("bm25", {}).get("pooled")
    pooled_queries = counts.get("queries", {}).get("pooled")
    if not all(isinstance(v, Mapping) for v in (dense, bm25, queries)):
        return _no_decision("primary per-repository hit counts are missing")
    repositories = sorted(set(per_repo_difference))
    tallies: dict[str, HitTally] = {}
    for repo in repositories:
        if repo not in dense or repo not in bm25 or repo not in queries:
            return _no_decision(f"{repo}: primary hit counts are missing")
        tallies[repo] = HitTally(dense[repo], bm25[repo], queries[repo])
    pooled = HitTally(pooled_dense, pooled_bm25, pooled_queries)
    return decide(pooled, tallies)


def _dataset_binding_problem(
    results: Mapping[str, object], dataset: EvaluationDataset, raw: bytes
) -> str | None:
    digest = results.get("dataset_sha256")
    if not isinstance(digest, str) or digest != hashlib.sha256(raw).hexdigest():
        return "result dataset SHA-256 does not match the supplied dataset file"
    named = results.get("repositories")
    if not isinstance(named, list):
        return "result file has no repositories list"
    if sorted(str(x) for x in named) != sorted(dataset.repositories):
        return "result repositories do not match the dataset repositories"
    counts = results.get("counts")
    if not isinstance(counts, Mapping):
        return "result file has no counts"
    queries = Counter(query.repository for query in dataset.queries)
    clusters = {(query.repository, query.cluster_id) for query in dataset.queries}
    forms = {
        form: sum(form in query.eligible_forms for query in dataset.queries)
        for form in ("title", "title_body")
    }
    expected = {
        "queries": len(dataset.queries),
        "queries_by_repository": dict(sorted(queries.items())),
        "query_forms": forms,
        "clusters": len(clusters),
        "clusters_by_repository": {
            repository: len({c for r, c in clusters if r == repository})
            for repository in sorted(dataset.repositories)
        },
    }
    for key, value in expected.items():
        if counts.get(key) != value:
            return f"result counts do not match the dataset ({key})"
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, nargs="?", default=Path("runs/r6/results.json"))
    parser.add_argument("--dataset", type=Path, default=Path("runs/r6/dataset.json"))
    parser.add_argument("--protocol-freeze", type=Path)
    parser.add_argument("--dataset-freeze", type=Path)
    args = parser.parse_args(argv)
    raw = json.loads(args.results.read_text())
    named = raw.get("repositories") if isinstance(raw, Mapping) else None
    if not isinstance(named, list) or not named:
        raise ValueError("result file has no repositories list; refusing to decide")
    raw_dataset = args.dataset.read_bytes()
    dataset = load_dataset(args.dataset)
    problem = _dataset_binding_problem(raw, dataset, raw_dataset)
    if problem is not None:
        raise ValueError(problem)
    final_named = bool(set(str(x) for x in named) & FINAL_REPOSITORIES) or bool(
        set(dataset.repositories) & FINAL_REPOSITORIES
    )
    if final_named or args.dataset_freeze is not None or args.protocol_freeze is not None:
        guard_for_scoring(args.dataset, args.protocol_freeze, args.dataset_freeze)
    require_r6_database(sorted(dataset.repositories))
    decision = decide_from_results(raw)
    print(decision.text)
    print(json.dumps(decision.as_dict(), sort_keys=True))
    return 0


if __name__ == "__main__":
    from issuesense.safe_output import run_safely

    raise SystemExit(run_safely(main))
