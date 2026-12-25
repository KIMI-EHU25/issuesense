from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))

import r6_decide  # type: ignore[import-not-found]  # noqa: E402
import r6_guard  # type: ignore[import-not-found]  # noqa: E402

REPOS = ("microsoft/playwright", "vitejs/vite", "pydantic/pydantic")


def _t(dense: Any, bm25: Any, queries: Any = 100) -> r6_decide.HitTally:
    return r6_decide.HitTally(dense, bm25, queries)


THREE = {repo: _t(10, 10) for repo in REPOS}


def test_decision_line1_whole_number_zero_or_negative() -> None:
    for dense, bm25 in ((50, 50), (49, 50)):
        decision = r6_decide.decide(_t(dense, bm25), THREE)
        assert decision.line == 1
        assert decision.default == "bm25"


def test_decision_line2_exactly_three_points_is_not_worse_for_all_pairs() -> None:
    pooled = _t(60, 50)
    for bm25 in range(3, 101):
        tallies = {**THREE, REPOS[0]: _t(bm25 - 3, bm25)}
        decision = r6_decide.decide(pooled, tallies)
        assert decision.line == 2, (bm25, decision.text)
    for dense, bm25 in ((4, 7), (40, 43)):
        assert r6_decide.decide(pooled, {**THREE, REPOS[0]: _t(dense, bm25)}).line == 2


def test_decision_line3_two_or_three_repositories_more_than_three_points_worse() -> None:
    two = {**THREE, REPOS[0]: _t(4, 8), REPOS[1]: _t(40, 44)}
    assert r6_decide.decide(_t(60, 50), two).line == 3
    three = {repo: _t(4, 8) for repo in REPOS}
    assert r6_decide.decide(_t(50, 30), three).line == 3
    assert r6_decide.decide(_t(60, 50), two).default == "bm25"


def test_decision_line4_exactly_one_repository_more_than_three_points_worse() -> None:
    one = {**THREE, REPOS[0]: _t(4, 8)}
    decision = r6_decide.decide(_t(60, 50), one)
    assert decision.line == 4
    assert decision.default == "advisor"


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


def test_final_repositories_are_refused_without_a_freeze_record() -> None:
    assert not r6_guard.DEFAULT_FREEZE_RECORD.exists()
    for repo in sorted(r6_guard.FINAL_REPOSITORIES):
        with pytest.raises(r6_guard.R6FreezeError, match="committed freeze record"):
            r6_guard.guard_repositories([repo])
    assert r6_guard.guard_repositories(["astral-sh/uv", "astral-sh/ruff"]) is None


def _record() -> dict[str, object]:
    return {
        "schema": "issuesense-r6-freeze-v1",
        "protocol_sha256": r6_guard.protocol_sha256(),
        "code_commit": "0" * 40,
        "approval": {"manager": "test", "advisor": "test", "date": "2026-12-25"},
    }


def test_guard_accepts_a_complete_supplied_record_only(tmp_path: Path) -> None:
    path = tmp_path / "freeze.json"
    path.write_text(json.dumps(_record()))
    record = r6_guard.guard_repositories(["microsoft/playwright"], path)
    assert record is not None
    assert record["schema"] == "issuesense-r6-freeze-v1"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("protocol_sha256", "0" * 64),
        ("code_commit", "not-a-commit"),
        ("approval", {}),
        ("approval", None),
    ],
)
def test_guard_refuses_incomplete_or_wrong_record(
    tmp_path: Path, field: str, value: object
) -> None:
    payload = _record()
    payload[field] = value
    path = tmp_path / "freeze.json"
    path.write_text(json.dumps(payload))
    with pytest.raises(r6_guard.R6FreezeError):
        r6_guard.guard_repositories(["vitejs/vite"], path)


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


def test_decide_from_results_uses_whole_number_counts_and_prints_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    results = _results()
    assert r6_decide.decide_from_results(results).line == 2
    path = tmp_path / "results.json"
    path.write_text(json.dumps(results))
    assert r6_decide.main([str(path)]) == 0
    captured = capsys.readouterr()
    assert "LINE 2" in captured.out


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
