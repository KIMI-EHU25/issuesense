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
from tests.git_checkout import clean_checkout_only  # noqa: E402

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


def _three_repository_dataset(tmp_path: Path) -> tuple[Path, list[str]]:
    import hashlib

    from issuesense.evaluation.dataset import (
        DatasetQuery,
        DatasetRepository,
        EvaluationDataset,
    )

    repos = ["astral-sh/uv", "astral-sh/ruff", "example/third"]
    datasets = {
        repo: DatasetRepository(
            slug=repo,
            fingerprint="a" * 64,
            extracted_at="2026-12-25T00:00:00+00:00",
            issue_count=31,
            version_count=31,
            link_count=0,
            link_accounting={},
            query_count=30,
        )
        for repo in repos
    }
    queries = tuple(
        DatasetQuery(
            repository=repo,
            number=number,
            cluster_id=1,
            earlier_cluster_members=(999,),
            direct_target=999,
            direct_target_earlier=True,
            eligible_forms=("title",),
        )
        for repo in repos
        for number in range(1, 31)
    )
    dataset = EvaluationDataset(
        name="invented-three",
        extracted_at="2026-12-25T00:00:00+00:00",
        fingerprint_version="test-fingerprint",
        repositories=datasets,
        queries=queries,
        excluded_sources=(),
    )
    path = tmp_path / "dataset.json"
    r6_dataset.write_frozen_dataset(dataset, path)
    assert hashlib.sha256(path.read_bytes()).hexdigest()
    return path, repos


@clean_checkout_only
@pytest.mark.parametrize(
    ("dense", "bm25", "line"),
    [
        ([10, 10, 10], [10, 10, 10], 1),
        ([15, 15, 15], [10, 10, 10], 2),
        ([0, 0, 30], [5, 5, 10], 3),
        ([4, 25, 30], [8, 10, 10], 4),
    ],
)
def test_three_repository_main_reaches_each_line(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    dense: list[int],
    bm25: list[int],
    line: int,
) -> None:
    import hashlib
    import subprocess

    import r6_freeze  # type: ignore[import-not-found]

    repos = ["astral-sh/uv", "astral-sh/ruff", "example/third"]
    dataset_path = tmp_path / "dataset.json"
    from issuesense.evaluation.dataset import (
        DatasetQuery,
        DatasetRepository,
        EvaluationDataset,
    )

    dataset = EvaluationDataset(
        name="invented-three",
        extracted_at="2026-12-25T00:00:00+00:00",
        fingerprint_version="test-fingerprint",
        repositories={
            repo: DatasetRepository(
                slug=repo,
                fingerprint="a" * 64,
                extracted_at="2026-12-25T00:00:00+00:00",
                issue_count=31,
                version_count=31,
                link_count=0,
                link_accounting={},
                query_count=30,
            )
            for repo in repos
        },
        queries=tuple(
            DatasetQuery(
                repository=repo,
                number=number,
                cluster_id=1,
                earlier_cluster_members=(999,),
                direct_target=999,
                direct_target_earlier=True,
                eligible_forms=("title",),
            )
            for repo in repos
            for number in range(1, 31)
        ),
        excluded_sources=(),
    )
    r6_dataset.write_frozen_dataset(dataset, dataset_path)
    raw = json.loads((ROOT / "eval" / "r2b-models.json").read_text())["libraries"]
    env = {
        "python": "3.12.13",
        "libraries": {k: v for k, v in raw.items() if k != "python"},
    }
    head = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    protocol_path = tmp_path / "r6-protocol-freeze.json"
    protocol_path.write_text(
        json.dumps(
            {
                "schema": "issuesense-r6-protocol-freeze-v1",
                "created_at": "2026-12-25T00:00:00+00:00",
                "protocol_sha256": r6_freeze.protocol_sha256(),
                "code_commit": head,
                "settings_sha256": r6_freeze._sha(r6_freeze.SETTINGS_PATH),
                "model_manifest_sha256": r6_freeze._sha(r6_freeze.MODEL_MANIFEST_PATH),
                **env,
                "rehearsal": {
                    "history_rule": "r6",
                    "dataset_sha256": "a" * 64,
                    "results_sha256": "b" * 64,
                    "per_query_sha256": "c" * 64,
                },
                "approval": {"manager": "test", "advisor": "test", "date": "2026-12-25"},
            }
        )
    )
    freeze_path = r6_freeze.write_dataset_freeze(
        dataset_path, protocol_path, tmp_path / "freeze.json"
    )
    monkeypatch.setattr(r6_freeze, "_check_models", lambda: None)
    monkeypatch.setattr(r6_freeze, "current_environment", lambda: env)
    monkeypatch.setattr(r6_decide, "require_r6_database", lambda *a, **k: "issuesense_eval")
    counts = {
        "queries": 90,
        "queries_by_repository": {repo: 30 for repo in repos},
        "query_forms": {"title": 90, "title_body": 0},
        "clusters": 3,
        "clusters_by_repository": {repo: 1 for repo in repos},
    }
    hit_counts = {
        "dense": {"per_repository": dict(zip(repos, dense, strict=True)), "pooled": sum(dense)},
        "bm25": {"per_repository": dict(zip(repos, bm25, strict=True)), "pooled": sum(bm25)},
        "queries": {"per_repository": {repo: 30 for repo in repos}, "pooled": 90},
    }
    results = {
        "dataset_sha256": hashlib.sha256(dataset_path.read_bytes()).hexdigest(),
        "repositories": repos,
        "counts": counts,
        "primary": {
            "difference": {
                "pooled": {"point": (sum(dense) - sum(bm25)) / 90},
                "per_repository": {
                    repo: {"point": (d - b) / 30}
                    for repo, d, b in zip(repos, dense, bm25, strict=True)
                },
            },
            "hit_counts": hit_counts,
        },
    }
    results_path = tmp_path / "results.json"
    results_path.write_text(json.dumps(results))
    assert (
        r6_decide.main(
            [
                str(results_path),
                "--dataset",
                str(dataset_path),
                "--protocol-freeze",
                str(protocol_path),
                "--dataset-freeze",
                str(freeze_path),
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert f"LINE {line}" in out
