from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))

import r6_dataset  # type: ignore[import-not-found]  # noqa: E402
import r6_decide  # type: ignore[import-not-found]  # noqa: E402

from issuesense.evaluation.dataset import load_dataset  # noqa: E402

REPOS = ("microsoft/playwright", "vitejs/vite", "pydantic/pydantic")
DEV = ROOT / "eval" / "datasets" / "dev-v1.json"


def _t(dense: Any, bm25: Any, queries: Any = 100) -> r6_decide.HitTally:
    return r6_decide.HitTally(dense, bm25, queries)


THREE = {repo: _t(10, 10) for repo in REPOS}


def _decide_from_tallies(tallies: dict[str, r6_decide.HitTally]) -> r6_decide.Decision:
    pooled = _t(
        sum(int(t.dense_hits or 0) for t in tallies.values()),
        sum(int(t.bm25_hits or 0) for t in tallies.values()),
        sum(int(t.queries or 0) for t in tallies.values()),
    )
    return r6_decide.decide(pooled, tallies)


def test_decision_line1_whole_number_zero_or_negative() -> None:
    assert _decide_from_tallies(THREE).line == 1
    assert _decide_from_tallies(THREE).default == "bm25"
    slightly_negative = {**THREE, REPOS[0]: _t(9, 10)}
    assert _decide_from_tallies(slightly_negative).line == 1


def test_decision_line2_exactly_three_points_is_not_worse_for_all_pairs() -> None:
    baseline = {REPOS[1]: _t(60, 50), REPOS[2]: _t(60, 50)}
    for bm25 in range(3, 101):
        tallies = {**baseline, REPOS[0]: _t(bm25 - 3, bm25)}
        decision = _decide_from_tallies(tallies)
        assert decision.line == 2, (bm25, decision.text)
    for dense, bm25 in ((4, 7), (40, 43)):
        tallies = {**baseline, REPOS[0]: _t(dense, bm25)}
        assert _decide_from_tallies(tallies).line == 2


def test_decision_line3_two_repositories_more_than_three_points_worse() -> None:
    two = {**THREE, REPOS[0]: _t(4, 8), REPOS[1]: _t(40, 44), REPOS[2]: _t(60, 50)}
    assert _decide_from_tallies(two).line == 3
    assert _decide_from_tallies(two).default == "bm25"


def test_decision_line4_exactly_one_repository_more_than_three_points_worse() -> None:
    one = {**THREE, REPOS[0]: _t(4, 8), REPOS[1]: _t(60, 50), REPOS[2]: _t(60, 50)}
    decision = _decide_from_tallies(one)
    assert decision.line == 4
    assert decision.default == "advisor"


def test_decision_no_decision_for_inconsistent_pooled_or_repository_names() -> None:
    assert r6_decide.decide(_t(61, 50), THREE).line is None
    assert "add up" in r6_decide.decide(_t(61, 50), THREE).text
    assert r6_decide.decide(_t(60, 49), THREE).line is None
    assert r6_decide.decide(_t(60, 50, 99), THREE).line is None
    renamed = {"other/" + repo: tally for repo, tally in THREE.items()}
    assert _decide_from_tallies(renamed).line == 1  # decide itself has no names list


def test_decision_no_decision_for_undefined_or_missing_counts() -> None:
    nan = {**THREE, REPOS[0]: _t(float("nan"), 7)}
    assert r6_decide.decide(_t(60, 50), nan).line is None
    assert "undefined" in r6_decide.decide(_t(60, 50), nan).text
    assert r6_decide.decide(_t(float("nan"), 50), THREE).line is None
    assert r6_decide.decide(None, THREE).line is None
    assert r6_decide.decide(_t(60, 50), {REPOS[0]: _t(10, 10)}).line is None
    no_queries = {**THREE, REPOS[0]: _t(0, 0, 0)}
    decision = r6_decide.decide(_t(60, 50), no_queries)
    assert decision.line is None
    assert f"{REPOS[0]}: no eligible primary queries" in decision.text
    assert r6_decide.decide(_t(60, 50, 0), THREE).line is None
    assert "no eligible primary queries" in r6_decide.decide(_t(60, 50, 0), THREE).text


def _results() -> dict[str, object]:
    return {
        "repositories": ["astral-sh/uv", "astral-sh/ruff", "example/third"],
        "primary": {
            "difference": {
                "pooled": {"point": 0.05},
                "per_repository": {
                    "astral-sh/uv": {"point": 0.01},
                    "astral-sh/ruff": {"point": 0.08},
                    "example/third": {"point": 0.06},
                },
            },
            "hit_counts": {
                "dense": {
                    "pooled": 60,
                    "per_repository": {
                        "astral-sh/uv": 20,
                        "astral-sh/ruff": 20,
                        "example/third": 20,
                    },
                },
                "bm25": {
                    "pooled": 50,
                    "per_repository": {
                        "astral-sh/uv": 17,
                        "astral-sh/ruff": 17,
                        "example/third": 16,
                    },
                },
                "queries": {
                    "pooled": 100,
                    "per_repository": {
                        "astral-sh/uv": 30,
                        "astral-sh/ruff": 30,
                        "example/third": 40,
                    },
                },
            },
        },
    }


def test_decide_from_results_uses_whole_number_counts() -> None:
    results = _results()
    assert r6_decide.decide_from_results(results).line == 2


def test_decide_from_results_refuses_repositories_not_named_in_result() -> None:
    results = _results()
    results["repositories"] = ["microsoft/playwright", "vitejs/vite", "pydantic/pydantic"]
    decision = r6_decide.decide_from_results(results)
    assert decision.line is None
    assert "do not match" in decision.text


def _dev_results(tmp_path: Path) -> tuple[dict[str, object], Path]:
    import hashlib

    dataset_path = tmp_path / "dataset.json"
    r6_dataset.write_frozen_dataset(load_dataset(DEV), dataset_path)
    dataset = load_dataset(dataset_path)
    from collections import Counter

    clusters = {(q.repository, q.cluster_id) for q in dataset.queries}
    results: dict[str, object] = {
        "dataset_sha256": hashlib.sha256(dataset_path.read_bytes()).hexdigest(),
        "repositories": sorted(dataset.repositories),
        "counts": {
            "queries": len(dataset.queries),
            "queries_by_repository": dict(
                sorted(Counter(q.repository for q in dataset.queries).items())
            ),
            "query_forms": {
                form: sum(form in q.eligible_forms for q in dataset.queries)
                for form in ("title", "title_body")
            },
            "clusters": len(clusters),
            "clusters_by_repository": {
                repo: len({c for r, c in clusters if r == repo})
                for repo in sorted(dataset.repositories)
            },
        },
    }
    return results, dataset_path


def test_decision_main_requires_dataset_hash_repository_and_count_binding(tmp_path: Path) -> None:
    results, dataset_path = _dev_results(tmp_path)
    from issuesense.evaluation.dataset import load_dataset

    dataset = load_dataset(dataset_path)
    raw = dataset_path.read_bytes()
    assert r6_decide._dataset_binding_problem(results, dataset, raw) is None
    for field, value in (
        ("dataset_sha256", "0" * 64),
        ("repositories", ["microsoft/playwright", "vitejs/vite", "pydantic/pydantic"]),
        ("counts", {"queries": len(dataset.queries) + 1}),
    ):
        changed = {**results, field: value}
        assert r6_decide._dataset_binding_problem(changed, dataset, raw) is not None
    path = tmp_path / "results.json"
    no_repos = {key: value for key, value in results.items() if key != "repositories"}
    path.write_text(json.dumps(no_repos))
    with pytest.raises(ValueError, match="no repositories"):
        r6_decide.main([str(path), "--dataset", str(dataset_path)])


def test_decide_from_results_no_decision_instead_of_key_error() -> None:
    results = _results()
    primary = results["primary"]
    assert isinstance(primary, dict)
    del primary["hit_counts"]["queries"]["per_repository"]["astral-sh/uv"]
    decision = r6_decide.decide_from_results(results)
    assert decision.line is None
    assert "astral-sh/uv" in decision.text and "missing" in decision.text

    nan_results = _results()
    nan_primary = nan_results["primary"]
    assert isinstance(nan_primary, dict)
    nan_primary["difference"]["per_repository"]["astral-sh/uv"]["point"] = float("nan")
    decision = r6_decide.decide_from_results(nan_results)
    assert decision.line is None
    assert "undefined" in decision.text
