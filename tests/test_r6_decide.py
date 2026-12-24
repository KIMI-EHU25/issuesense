from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))

import r6_decide  # type: ignore[import-not-found]  # noqa: E402
import r6_guard  # type: ignore[import-not-found]  # noqa: E402

THREE = {"microsoft/playwright": 0.0, "vitejs/vite": 0.0, "pydantic/pydantic": 0.0}


def test_decision_line1_zero_or_negative() -> None:
    assert r6_decide.decide(0.0, THREE).line == 1
    assert r6_decide.decide(-0.0001, THREE).line == 1
    assert r6_decide.decide(0.0, THREE).default == "bm25"


def test_decision_line2_positive_and_no_repository_below_three_points() -> None:
    exactly = {**THREE, "microsoft/playwright": -0.03}
    decision = r6_decide.decide(0.0001, exactly)
    assert decision.line == 2
    assert decision.default == "dense"
    assert r6_decide.decide(0.05, THREE).line == 2


def test_decision_line3_two_or_three_repositories_below_three_points() -> None:
    two = {**THREE, "microsoft/playwright": -0.03 - 1e-12, "vitejs/vite": -0.04}
    assert r6_decide.decide(0.05, two).line == 3
    three = {k: -0.04 for k in THREE}
    assert r6_decide.decide(0.05, three).line == 3
    assert r6_decide.decide(0.05, two).default == "bm25"


def test_decision_line4_exactly_one_repository_below_three_points() -> None:
    one = {
        **THREE,
        "microsoft/playwright": math.nextafter(-0.03, -math.inf),
    }
    decision = r6_decide.decide(0.05, one)
    assert decision.line == 4
    assert decision.default == "advisor"


def test_decision_requires_exactly_three_repositories() -> None:
    with pytest.raises(ValueError, match="three"):
        r6_decide.decide(0.05, {"a": 0.0})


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


def test_decide_from_results_reads_primary_difference_and_prints_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    results = {
        "repositories": ["astral-sh/uv", "astral-sh/ruff", "example/third"],
        "primary": {
            "difference": {
                "pooled": {"point": 0.05},
                "per_repository": {
                    "astral-sh/uv": {"point": 0.01},
                    "astral-sh/ruff": {"point": 0.08},
                    "example/third": {"point": 0.06},
                },
            }
        },
    }
    assert r6_decide.decide_from_results(results).line == 2
    path = tmp_path / "results.json"
    path.write_text(json.dumps(results))
    assert r6_decide.main([str(path)]) == 0
    captured = capsys.readouterr()
    assert "LINE 2" in captured.out
